#!/usr/bin/env python3
"""
Enhanced Quarto documentation generator from Pydantic models.
Uses source code structure to automatically group fields.
"""

import ast
import inspect
import textwrap
from typing import Any, TypedDict

import yaml
from pydantic import BaseModel

from axolotl.utils.schemas.config import AxolotlInputConfig


class FieldAssignment(TypedDict):
    """Location of a field assignment in the model source."""

    name: str
    lineno: int
    end_lineno: int


class FieldGroup(TypedDict):
    """A group of related configuration fields."""

    title: str
    fields: list[str]
    description: str | None


class QuartoGenerator:
    """Generate Quarto documentation from Pydantic models."""

    def _wrap_comment(self, text: str, width: int = 88) -> list[str]:
        """Wrap a comment to specified width, accounting for '# ' prefix."""
        if not text.strip():
            return ["#"]

        # Account for "# " prefix (2 characters)
        content_width = width - 2
        wrapped_lines = textwrap.wrap(text, width=content_width)
        return [f"# {line}" for line in wrapped_lines]

    def _extract_type_from_source(
        self, model_class: type[BaseModel], field_name: str
    ) -> str:
        """Extract the actual type annotation text from source code."""
        try:
            source = inspect.getsource(model_class)
            tree = ast.parse(source)
        except (OSError, TypeError):
            return "unknown"

        # Find the class definition
        class_node = None
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == model_class.__name__:
                class_node = node
                break

        if not class_node:
            return "unknown"

        # Find the field assignment
        for node in class_node.body:
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                if node.target.id == field_name and node.annotation:
                    # Convert the AST annotation back to source text
                    return ast.unparse(node.annotation)

        return "unknown"

    def _default_field_group(self, model_class: type[BaseModel]) -> FieldGroup:
        """Build the fallback group used when source inspection is unavailable."""
        return {
            "title": "Configuration Options",
            "fields": list(model_class.model_fields.keys()),
            "description": None,
        }

    def _starts_new_group(
        self,
        field_assignments: list[FieldAssignment],
        index: int,
        source_lines: list[str],
    ) -> bool:
        """Return whether the field at index starts a new documentation group."""
        if index == 0:
            return True

        previous_end_line = field_assignments[index - 1]["end_lineno"]
        current_line = field_assignments[index]["lineno"]
        lines_between = source_lines[previous_end_line : current_line - 1]
        has_blank_line = any(line.strip() == "" for line in lines_between)
        has_comment = any(line.strip().startswith("#") for line in lines_between)
        return has_blank_line or has_comment or current_line - previous_end_line > 3

    def _extract_group_comment(
        self, source_lines: list[str], current_line: int
    ) -> tuple[str | None, str | None]:
        """Find a section comment preceding the field at current_line."""
        start_check = max(0, current_line - 5)
        for line_idx in range(start_check, current_line - 1):
            if line_idx >= len(source_lines):
                continue

            line = source_lines[line_idx].strip()
            if not line.startswith("#") or line.startswith("# "):
                continue

            comment_text = line.lstrip("#").strip()
            if comment_text and not comment_text.lower().startswith(
                ("todo", "fixme", "note")
            ):
                return comment_text.title(), comment_text

        return None, None

    def _extract_field_groups_from_source(
        self, model_class: type[BaseModel]
    ) -> list[FieldGroup]:
        """Extract field groups from source code based on blank lines and comments."""
        try:
            source = inspect.getsource(model_class)
            tree = ast.parse(source)
        except (OSError, TypeError):
            # Fallback if we can't get source code
            return [self._default_field_group(model_class)]

        groups: list[FieldGroup] = []
        current_group_fields: list[str] = []
        current_group_title: str | None = None
        current_group_comment: str | None = None

        # Find the class definition
        class_node = None
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == model_class.__name__:
                class_node = node
                break

        if not class_node:
            return [self._default_field_group(model_class)]

        # Parse the source lines to detect groupings
        source_lines = source.split("\n")

        # Find assignments that correspond to model fields
        field_assignments: list[FieldAssignment] = []
        for node in class_node.body:
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                field_name = node.target.id
                if field_name in model_class.model_fields:
                    field_assignments.append(
                        {
                            "name": field_name,
                            "lineno": node.lineno,
                            "end_lineno": getattr(node, "end_lineno", node.lineno),
                        }
                    )

        if not field_assignments:
            return [self._default_field_group(model_class)]

        # Sort by line number
        field_assignments.sort(key=lambda assignment: assignment["lineno"])

        # Group fields based on blank lines and comments
        for index, field_assignment in enumerate(field_assignments):
            field_name = field_assignment["name"]
            current_line = field_assignment["lineno"]

            is_new_group = self._starts_new_group(
                field_assignments, index, source_lines
            )

            if is_new_group and current_group_fields:
                # Save the previous group
                title = current_group_title or f"Group {len(groups) + 1}"
                groups.append(
                    {
                        "title": title,
                        "fields": current_group_fields.copy(),
                        "description": current_group_comment,
                    }
                )
                current_group_fields = []
                current_group_title = None
                current_group_comment = None

            # Look for a comment that might serve as a group title
            if is_new_group:
                current_group_title, current_group_comment = (
                    self._extract_group_comment(source_lines, current_line)
                )

            current_group_fields.append(field_name)

        # Add the final group
        if current_group_fields:
            title = current_group_title or f"Group {len(groups) + 1}"
            groups.append(
                {
                    "title": title,
                    "fields": current_group_fields,
                    "description": current_group_comment,
                }
            )

        # If no groups were created, create a default one
        if not groups:
            groups.append(self._default_field_group(model_class))

        return groups

    def _get_yaml_example(
        self, field_name: str, field_info: dict[str, Any]
    ) -> str | None:
        """Generate a YAML example for the field."""
        default = field_info.get("default")

        # Common examples based on field names
        examples = {
            "base_model": "./llama-7b-hf",
            "model_type": "AutoModelForCausalLM",
            "tokenizer_type": "AutoTokenizer",
            "sequence_len": 2048,
            "micro_batch_size": 2,
            "gradient_accumulation_steps": 1,
            "num_epochs": 4,
            "learning_rate": 0.00003,
            "warmup_steps": 100,
            "lora_r": 8,
            "lora_alpha": 16,
            "lora_dropout": 0.05,
            "lora_target_modules": ["q_proj", "v_proj"],
            "load_in_8bit": True,
            "bf16": True,
            "flash_attention": True,
            "gradient_checkpointing": True,
            "output_dir": "./completed-model",
            "wandb_project": "my-finetuning-project",
        }

        if field_name in examples:
            return yaml.dump(
                {field_name: examples[field_name]}, default_style=None
            ).strip()

        if default is not None:
            return yaml.dump({field_name: default}, default_style=None).strip()

        return None

    def _model_field_description(self, model_field: Any) -> str:
        """Extract a description from a Pydantic model field."""
        description = ""
        json_schema_extra = model_field.json_schema_extra
        if isinstance(json_schema_extra, dict):
            extra_description = json_schema_extra.get("description")
            if isinstance(extra_description, str):
                description = extra_description

        if not description and model_field.description:
            description = str(model_field.description)

        return description

    def _model_field_default(self, model_field: Any) -> Any:
        """Extract the user-facing default value from a Pydantic model field."""
        default_value = model_field.default
        if default_value is None or str(default_value) == "PydanticUndefined":
            return None
        return default_value

    def _properties_from_model_fields(
        self, model_class: type[BaseModel]
    ) -> tuple[dict[str, dict[str, Any]], list[str]]:
        """Build JSON-schema-like properties directly from model fields."""
        properties: dict[str, dict[str, Any]] = {}
        required: list[str] = []

        for field_name, model_field in model_class.model_fields.items():
            properties[field_name] = {
                "type": "unknown",
                "description": self._model_field_description(model_field),
                "default": self._model_field_default(model_field),
            }

            if model_field.is_required():
                required.append(field_name)

        return properties, required

    def generate_qmd(
        self, model_class: type[BaseModel], title: str | None = None
    ) -> str:
        """Auto-generate config reference documentation."""

        if title is None:
            title = f"{model_class.__name__} Reference"

        # Try to get JSON schema, with fallback for serialization issues
        try:
            schema = model_class.model_json_schema()
            properties = schema.get("properties", {})
            required = schema.get("required", [])
        except (TypeError, ValueError) as exc:
            print(
                f"Warning: Could not generate JSON schema ({exc}). "
                "Using model fields instead."
            )
            properties, required = self._properties_from_model_fields(model_class)

        # Extract field groups from source code
        field_groups = self._extract_field_groups_from_source(model_class)

        # Start building QMD content
        qmd_lines = [
            "---",
            f"title: {title}",
            "description: A complete list of all configuration options.",
            "---",
            "",
        ]

        # Generate one big code block with all fields
        qmd_lines.append("```yaml")

        for i, group in enumerate(field_groups):
            if not group["fields"]:
                continue

            # Add blank line between groups (except before first group)
            if i > 0:
                qmd_lines.append("")

            # Process fields in the order they appear in source
            for field_name in group["fields"]:
                if field_name not in properties:
                    continue

                field_info = properties[field_name]
                field_type = self._extract_type_from_source(model_class, field_name)
                is_required = field_name in required

                description = field_info.get("description", "")
                default = field_info.get("default")

                # Add wrapped comment for description
                if description:
                    wrapped_lines = self._wrap_comment(description)
                    qmd_lines.extend(wrapped_lines)

                line = f"{field_name}: {field_type}"
                if default is not None:
                    line += f" = {default}"
                if is_required:
                    line += " (required)"
                qmd_lines.append(line)

        qmd_lines.append("```")

        return "\n".join(qmd_lines)


# Usage example
def main():
    """Example usage of the enhanced generator."""
    generator = QuartoGenerator()

    print("Generating config reference content...")
    qmd_content = generator.generate_qmd(AxolotlInputConfig, "Config Reference")

    print("Writing to file...")
    with open("docs/config-reference.qmd", "w", encoding="utf-8") as f:
        f.write(qmd_content)
    print("Done!")


if __name__ == "__main__":
    main()

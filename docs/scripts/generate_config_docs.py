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


class _FieldAssignment(TypedDict):
    """Location of a model field assignment in the source code."""

    name: str
    lineno: int
    end_lineno: int


class _FieldGroup(TypedDict):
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

    @staticmethod
    def _find_class_node(source: str, class_name: str) -> ast.ClassDef | None:
        """Find a class definition in parsed source code."""
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == class_name:
                return node

        return None

    def _extract_type_from_source(
        self, model_class: type[BaseModel], field_name: str
    ) -> str:
        """Extract the actual type annotation text from source code."""
        try:
            source = inspect.getsource(model_class)
        except (OSError, TypeError):
            return "unknown"

        class_node = self._find_class_node(source, model_class.__name__)
        if class_node is None:
            return "unknown"

        # Find the field assignment
        for node in class_node.body:
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                if node.target.id == field_name and node.annotation:
                    # Convert the AST annotation back to source text
                    return ast.unparse(node.annotation)

        return "unknown"

    @staticmethod
    def _default_group(model_class: type[BaseModel]) -> _FieldGroup:
        """Build the fallback group used when source information is unavailable."""
        return {
            "title": "Configuration Options",
            "fields": list(model_class.model_fields.keys()),
            "description": None,
        }

    @staticmethod
    def _find_group_comment(
        source_lines: list[str], current_line: int
    ) -> tuple[str | None, str | None]:
        """Find a section comment preceding the given source line."""
        group_title: str | None = None
        group_comment: str | None = None
        start_check = max(0, current_line - 5)

        for line_idx in range(start_check, current_line - 1):
            if line_idx >= len(source_lines):
                continue

            line = source_lines[line_idx].strip()
            if line.startswith("#") and not line.startswith("# "):
                comment_text = line.lstrip("#").strip()
                if comment_text and not comment_text.lower().startswith(
                    ("todo", "fixme", "note")
                ):
                    group_title = comment_text.title()
                    group_comment = comment_text

        return group_title, group_comment

    def _extract_field_groups_from_source(
        self, model_class: type[BaseModel]
    ) -> list[_FieldGroup]:
        """Extract field groups from source code based on blank lines and comments."""
        try:
            source = inspect.getsource(model_class)
        except (OSError, TypeError):
            return [self._default_group(model_class)]

        class_node = self._find_class_node(source, model_class.__name__)
        if class_node is None:
            return [self._default_group(model_class)]

        # Parse the source lines to detect groupings
        source_lines = source.split("\n")

        # Find assignments that correspond to model fields
        field_assignments: list[_FieldAssignment] = []
        for node in class_node.body:
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                field_name = node.target.id
                if field_name in model_class.model_fields:
                    end_lineno = node.end_lineno or node.lineno
                    field_assignments.append(
                        {
                            "name": field_name,
                            "lineno": node.lineno,
                            "end_lineno": end_lineno,
                        }
                    )

        if not field_assignments:
            return [self._default_group(model_class)]

        # Sort by line number
        field_assignments.sort(key=lambda assignment: assignment["lineno"])

        groups: list[_FieldGroup] = []
        current_group_fields: list[str] = []
        current_group_title: str | None = None
        current_group_comment: str | None = None

        # Group fields based on blank lines and comments
        for i, assignment in enumerate(field_assignments):
            field_name = assignment["name"]
            current_line = assignment["lineno"]

            # Check if this starts a new group (blank line before or significant gap)
            is_new_group = i == 0
            if i > 0:
                prev_end_line = field_assignments[i - 1]["end_lineno"]

                # Check for blank lines or comments between fields
                lines_between = source_lines[prev_end_line : current_line - 1]
                has_blank_line = any(line.strip() == "" for line in lines_between)
                has_comment = any(
                    line.strip().startswith("#") for line in lines_between
                )

                # Start new group for a blank line, comment, or significant gap
                line_gap = current_line - prev_end_line
                is_new_group = has_blank_line or has_comment or line_gap > 3

            if is_new_group:
                if current_group_fields:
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
                current_group_title, current_group_comment = self._find_group_comment(
                    source_lines, current_line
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
            groups.append(self._default_group(model_class))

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

    def generate_qmd(
        self, model_class: type[BaseModel], title: str | None = None
    ) -> str:
        """Auto-generate config reference documentation."""

        if title is None:
            title = f"{model_class.__name__} Reference"

        properties: dict[str, Any] = {}
        required: list[str] = []

        # Try to get JSON schema, with fallback for serialization issues
        try:
            schema = model_class.model_json_schema()
            properties = schema.get("properties", {})
            required = schema.get("required", [])
        except Exception as e:  # pylint: disable=broad-exception-caught
            print(
                f"Warning: Could not generate JSON schema ({e}). Using model fields instead."
            )
            # Fallback: use model fields directly
            for field_name, field_info in model_class.model_fields.items():
                # Extract description from json_schema_extra or field info
                description = ""
                json_schema_extra = field_info.json_schema_extra
                if isinstance(json_schema_extra, dict):
                    extra_description = json_schema_extra.get("description")
                    if isinstance(extra_description, str):
                        description = extra_description
                elif field_info.description:
                    description = field_info.description

                # Get default value
                default_val: Any = None
                if field_info.default is not None:
                    # Handle special Pydantic default markers
                    if str(field_info.default) != "PydanticUndefined":
                        default_val = field_info.default

                properties[field_name] = {
                    "type": "unknown",
                    "description": description,
                    "default": default_val,
                }

                if field_info.is_required():
                    required.append(field_name)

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

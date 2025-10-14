"""
Prompt loading and management utilities.
"""

import os
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class PromptInfo:
    """Information about a loaded prompt."""
    name: str
    content: str
    filepath: str
    token_count: Optional[int] = None
    description: Optional[str] = None


class PromptLoader:
    """Load and manage prompts from text files."""

    def __init__(self, tokenizer=None):
        """
        Initialize prompt loader.

        Args:
            tokenizer: Optional tokenizer for counting tokens
        """
        self.tokenizer = tokenizer

    @staticmethod
    def load_from_file(filepath: str) -> str:
        """
        Load a single prompt from a text file.

        Args:
            filepath: Path to the prompt file

        Returns:
            Prompt content as string

        Raises:
            FileNotFoundError: If file doesn't exist
            IOError: If file can't be read
        """
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Prompt file not found: {filepath}")

        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()

        if not content.strip():
            raise ValueError(f"Prompt file is empty: {filepath}")

        return content

    def load_from_directory(
        self,
        directory: str,
        filenames: List[str]
    ) -> Dict[str, PromptInfo]:
        """
        Load multiple prompts from a directory.

        Args:
            directory: Directory containing prompt files
            filenames: List of filenames to load

        Returns:
            Dictionary mapping filename to PromptInfo
        """
        directory = Path(directory)
        prompts = {}

        for filename in filenames:
            filepath = directory / filename
            try:
                content = self.load_from_file(filepath)
                token_count = None
                if self.tokenizer:
                    token_count = len(self.tokenizer.encode(content))

                prompts[filename] = PromptInfo(
                    name=filename,
                    content=content,
                    filepath=str(filepath),
                    token_count=token_count
                )
            except Exception as e:
                print(f"Warning: Failed to load {filename}: {e}")

        return prompts

    @staticmethod
    def discover_prompts(
        directory: str,
        pattern: str = "*.txt"
    ) -> List[str]:
        """
        Discover all prompt files in a directory.

        Args:
            directory: Directory to search
            pattern: Glob pattern for matching files

        Returns:
            List of filenames found
        """
        directory = Path(directory)
        if not directory.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")

        files = sorted(directory.glob(pattern))
        return [f.name for f in files if f.is_file()]

    def get_prompt_info(
        self,
        prompt: str
    ) -> Dict[str, any]:
        """
        Get information about a prompt string.

        Args:
            prompt: The prompt text

        Returns:
            Dictionary with prompt statistics
        """
        info = {
            "length_chars": len(prompt),
            "length_words": len(prompt.split()),
            "length_lines": len(prompt.splitlines()),
        }

        if self.tokenizer:
            tokens = self.tokenizer.encode(prompt)
            info["length_tokens"] = len(tokens)

        return info

    @staticmethod
    def load_metadata(directory: str) -> Dict[str, dict]:
        """
        Load prompt metadata from JSON file.

        Args:
            directory: Directory containing metadata.json

        Returns:
            Dictionary of metadata, empty dict if file doesn't exist
        """
        metadata_path = Path(directory) / "metadata.json"
        if not metadata_path.exists():
            return {}

        with open(metadata_path, 'r', encoding='utf-8') as f:
            return json.load(f)

    def load_with_metadata(
        self,
        directory: str,
        filenames: List[str]
    ) -> Dict[str, PromptInfo]:
        """
        Load prompts with their metadata.

        Args:
            directory: Directory containing prompts and metadata.json
            filenames: List of prompt filenames

        Returns:
            Dictionary mapping filename to PromptInfo with metadata
        """
        prompts = self.load_from_directory(directory, filenames)
        metadata = self.load_metadata(directory)

        for filename, prompt_info in prompts.items():
            if filename in metadata:
                meta = metadata[filename]
                prompt_info.description = meta.get("description")
                # Override token count with expected if available
                if "expected_tokens" in meta and prompt_info.token_count:
                    expected = meta["expected_tokens"]
                    actual = prompt_info.token_count
                    if abs(expected - actual) / expected > 0.1:
                        print(f"Warning: {filename} token count mismatch: "
                              f"expected {expected}, got {actual}")

        return prompts

    def validate_prompts(
        self,
        prompts: Dict[str, PromptInfo],
        min_tokens: int = 100,
        max_tokens: int = 100000
    ) -> Tuple[bool, List[str]]:
        """
        Validate loaded prompts.

        Args:
            prompts: Dictionary of loaded prompts
            min_tokens: Minimum token count
            max_tokens: Maximum token count

        Returns:
            Tuple of (all_valid, list_of_errors)
        """
        errors = []

        for name, info in prompts.items():
            if not info.content.strip():
                errors.append(f"{name}: Empty prompt")

            if info.token_count:
                if info.token_count < min_tokens:
                    errors.append(f"{name}: Too short ({info.token_count} tokens)")
                if info.token_count > max_tokens:
                    errors.append(f"{name}: Too long ({info.token_count} tokens)")

        return len(errors) == 0, errors

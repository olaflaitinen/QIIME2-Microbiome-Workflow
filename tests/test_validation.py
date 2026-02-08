"""
Tests for freshbrew.utils.validation module.
"""

import pytest
from pathlib import Path
from freshbrew.utils.validation import (
    ValidationError,
    validate_path,
    validate_url,
    validate_github_url,
    validate_jdk_version,
    validate_coverage_threshold,
    validate_model_name,
)


class TestValidatePath:
    """Tests for validate_path function."""

    def test_valid_absolute_path(self, tmp_path: Path):
        """Test validation of existing absolute path."""
        test_file = tmp_path / "test.txt"
        test_file.write_text("test")
        
        result = validate_path(test_file, must_exist=True)
        assert result == test_file.resolve()

    def test_valid_directory(self, tmp_path: Path):
        """Test validation of existing directory."""
        result = validate_path(tmp_path, must_exist=True, must_be_dir=True)
        assert result.is_dir()

    def test_nonexistent_path_when_must_exist(self, tmp_path: Path):
        """Test error for nonexistent path when must_exist=True."""
        nonexistent = tmp_path / "nonexistent"
        
        with pytest.raises(ValidationError, match="does not exist"):
            validate_path(nonexistent, must_exist=True)

    def test_file_when_must_be_dir(self, tmp_path: Path):
        """Test error when file provided but directory expected."""
        test_file = tmp_path / "test.txt"
        test_file.write_text("test")
        
        with pytest.raises(ValidationError, match="not a directory"):
            validate_path(test_file, must_exist=True, must_be_dir=True)

    def test_directory_when_must_be_file(self, tmp_path: Path):
        """Test error when directory provided but file expected."""
        with pytest.raises(ValidationError, match="not a file"):
            validate_path(tmp_path, must_exist=True, must_be_file=True)


class TestValidateUrl:
    """Tests for validate_url function."""

    def test_valid_http_url(self):
        """Test validation of valid HTTP URL."""
        url = "http://example.com/path"
        result = validate_url(url)
        assert result == url

    def test_valid_https_url(self):
        """Test validation of valid HTTPS URL."""
        url = "https://example.com/path?query=1"
        result = validate_url(url)
        assert result == url

    def test_invalid_url_scheme(self):
        """Test error for invalid URL scheme."""
        with pytest.raises(ValidationError, match="Invalid URL scheme"):
            validate_url("ftp://example.com")

    def test_missing_netloc(self):
        """Test error for URL without network location."""
        with pytest.raises(ValidationError, match="Invalid URL"):
            validate_url("http://")


class TestValidateGitHubUrl:
    """Tests for validate_github_url function."""

    def test_valid_github_url(self):
        """Test validation of valid GitHub repository URL."""
        url = "https://github.com/owner/repo"
        owner, repo = validate_github_url(url)
        assert owner == "owner"
        assert repo == "repo"

    def test_github_url_with_trailing_slash(self):
        """Test GitHub URL with trailing slash."""
        url = "https://github.com/owner/repo/"
        owner, repo = validate_github_url(url)
        assert owner == "owner"
        assert repo == "repo"

    def test_github_url_with_git_suffix(self):
        """Test GitHub URL with .git suffix."""
        url = "https://github.com/owner/repo.git"
        owner, repo = validate_github_url(url)
        assert owner == "owner"
        assert repo == "repo"

    def test_invalid_github_host(self):
        """Test error for non-GitHub URL."""
        with pytest.raises(ValidationError, match="not a GitHub URL"):
            validate_github_url("https://gitlab.com/owner/repo")


class TestValidateJdkVersion:
    """Tests for validate_jdk_version function."""

    def test_valid_jdk_8(self):
        """Test validation of JDK 8."""
        result = validate_jdk_version(8)
        assert result == 8

    def test_valid_jdk_17(self):
        """Test validation of JDK 17."""
        result = validate_jdk_version(17)
        assert result == 17

    def test_valid_jdk_21(self):
        """Test validation of JDK 21."""
        result = validate_jdk_version(21)
        assert result == 21

    def test_invalid_jdk_version(self):
        """Test error for unsupported JDK version."""
        with pytest.raises(ValidationError, match="not supported"):
            validate_jdk_version(11)


class TestValidateCoverageThreshold:
    """Tests for validate_coverage_threshold function."""

    def test_valid_threshold_50(self):
        """Test validation of 50% threshold."""
        result = validate_coverage_threshold(50.0)
        assert result == 50.0

    def test_valid_threshold_0(self):
        """Test validation of 0% threshold."""
        result = validate_coverage_threshold(0.0)
        assert result == 0.0

    def test_valid_threshold_100(self):
        """Test validation of 100% threshold."""
        result = validate_coverage_threshold(100.0)
        assert result == 100.0

    def test_negative_threshold(self):
        """Test error for negative threshold."""
        with pytest.raises(ValidationError, match="between 0 and 100"):
            validate_coverage_threshold(-10.0)

    def test_threshold_over_100(self):
        """Test error for threshold over 100."""
        with pytest.raises(ValidationError, match="between 0 and 100"):
            validate_coverage_threshold(110.0)


class TestValidateModelName:
    """Tests for validate_model_name function."""

    def test_valid_model_name(self):
        """Test validation of valid model name."""
        result = validate_model_name("gemini-2.5-flash")
        assert result == "gemini-2.5-flash"

    def test_model_name_with_underscores(self):
        """Test model name with underscores."""
        result = validate_model_name("gpt_4o_mini")
        assert result == "gpt_4o_mini"

    def test_empty_model_name(self):
        """Test error for empty model name."""
        with pytest.raises(ValidationError, match="cannot be empty"):
            validate_model_name("")

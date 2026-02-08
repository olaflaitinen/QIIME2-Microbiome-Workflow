"""
Version information for FreshBrew.

This module provides version and metadata information for the FreshBrew package.
The version follows Semantic Versioning 2.0.0 (https://semver.org/).

Copyright (c) 2026 Olaf Yunus Laitinen Imanov
Licensed under the EUPL-1.2
"""

__title__ = "freshbrew"
__version__ = "1.0.0"
__author__ = "Olaf Yunus Laitinen Imanov"
__author_email__ = "oyli@dtu.dk"
__license__ = "EUPL-1.2"
__copyright__ = "Copyright (c) 2026 Olaf Yunus Laitinen Imanov"
__description__ = (
    "A comprehensive benchmark system for evaluating AI agents on Java code migration tasks"
)
__url__ = "https://github.com/olaflaitinen/freshbrew"

# Version tuple for programmatic comparison
VERSION_INFO = tuple(int(x) for x in __version__.split("."))

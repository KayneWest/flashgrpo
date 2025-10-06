"""
FlashGRPO Package Root

This file allows importing from the top-level flashgrpo directory.
All actual implementation is in the flashgrpo.flashgrpo subpackage.
"""

# Re-export everything from the actual package
from .flashgrpo import *
from .flashgrpo import __version__, __author__, __email__

# Make sure __all__ is properly exposed
from .flashgrpo import __all__

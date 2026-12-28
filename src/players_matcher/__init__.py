"""Player Matcher: fuzzy matching of player records across data providers."""

from players_matcher.matcher import (
    BidirectionalPlayerMatcher,
    PlayerNameProcessor,
    ProviderConfig,
    TfidfMatcher,
)

__version__ = "0.1.0"

__all__ = [
    "BidirectionalPlayerMatcher",
    "PlayerNameProcessor",
    "ProviderConfig",
    "TfidfMatcher",
    "__version__",
]

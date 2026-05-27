# Tracker registry — makes swapping trackers one line of config
from src.trackers.base_tracker    import BaseTracker
from src.trackers.botsort_tracker import BotSortTracker
from src.trackers.bytetrack_tracker import ByteTrackTracker

TRACKER_REGISTRY = {
    "botsort"   : BotSortTracker,
    "bytetrack" : ByteTrackTracker,
    # "fairmot"  : FairMOTTracker,   ← plug in later, zero other changes needed
}


def get_tracker(name: str, **kwargs) -> BaseTracker:
    name = name.lower()
    if name not in TRACKER_REGISTRY:
        raise ValueError(
            f"Unknown tracker: '{name}'. "
            f"Available: {list(TRACKER_REGISTRY.keys())}"
        )
    return TRACKER_REGISTRY[name](**kwargs)
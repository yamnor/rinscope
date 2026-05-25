from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlretrieve


CCD_URL = "https://files.wwpdb.org/pub/pdb/data/monomers/components.cif.gz"


@dataclass
class CCDCacheStatus:
    path: Path
    exists: bool
    age_days: float | None
    stale: bool
    version: str


class CCDCache:
    def __init__(self, cache_dir: str | Path | None = None) -> None:
        root = Path(cache_dir) if cache_dir else Path.home() / ".cache" / "rinscope"
        self.cache_dir = root
        self.path = self.cache_dir / "components.cif.gz"

    def status(self, stale_days: int = 7) -> CCDCacheStatus:
        if not self.path.exists():
            return CCDCacheStatus(self.path, False, None, True, "missing")
        mtime = datetime.fromtimestamp(self.path.stat().st_mtime, timezone.utc)
        age = (datetime.now(timezone.utc) - mtime).total_seconds() / 86400
        return CCDCacheStatus(self.path, True, age, age > stale_days, str(int(self.path.stat().st_mtime)))

    def refresh(self) -> CCDCacheStatus:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        urlretrieve(CCD_URL, self.path)
        return self.status()

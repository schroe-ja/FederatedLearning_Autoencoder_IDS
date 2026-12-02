import hashlib

import pandas as pd

PHASE = "phase"
SCENARIO_GROUP = "scenario_group"
DEVICE_GROUP = "device_group"

class DataPreparation:
    def add_metadata(self, df: pd.DataFrame, phase: str, scenario=None, device=None) -> pd.DataFrame:
        df = df.copy()

        df[PHASE] = phase
        df[SCENARIO_GROUP] = scenario
        df[DEVICE_GROUP] = device

        return df

    def url_hash(self, value: object) -> int:
        digest = hashlib.md5(str(value).encode("utf-8")).hexdigest()
        return int(digest[:8], 16) % 256
    
    def split_obfuscation(self, info: pd.DataFrame) -> pd.DataFrame:

        info = info.copy()

        combined_cols = [c for c in info.columns if c.startswith("obfuscation[")]

        if not combined_cols:
            raise ValueError("No matching obfuscation column")

        combined_col = combined_col[0]

        parts = info[combined_cols[0]].apply(
            lambda s: (str(s).split(",") + ["0"] * 4)[:4]
        )

        info["obfuscation_Size(Bytes)"] = parts.apply(lambda p: p[0])
        info["obfuscation_Strings"] = parts.apply(lambda p: p[1])
        info["obfuscation_Strings_per_kB"] = parts.apply(lambda p: p[2])
        info["obfuscation_Entropy"] = parts.apply(lambda p: p[3])
    
        return info
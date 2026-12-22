"""In-memory stand-ins for the Hopsworks client (so tests need no network or account)."""
import pandas as pd


class FakeFeature:
    def __init__(self, name): self.name = name


class FakeFeatureGroup:
    def __init__(self, name, primary_key, event_time, drop_inserts=False, fail_insert=False):
        self.name, self.primary_key, self.event_time = name, list(primary_key), event_time
        self.df = pd.DataFrame()
        self.drop_inserts, self.fail_insert = drop_inserts, fail_insert
        self.insert_calls = 0

    @property
    def features(self):
        return [FakeFeature(c) for c in self.df.columns]

    def insert(self, df, write_options=None):
        self.insert_calls += 1
        if self.fail_insert:
            raise RuntimeError("job failed")
        if self.drop_inserts:
            return
        both = pd.concat([self.df, df], ignore_index=True)
        self.df = both.drop_duplicates(subset=self.primary_key, keep="last").reset_index(drop=True)

    def select(self, cols):
        outer = self
        class Q:
            def read(self_inner):
                if outer.df.empty:
                    raise RuntimeError("empty feature group")
                return outer.df[list(cols)].copy()
        return Q()

    def read(self):
        return self.df.copy()


class FakeFeatureStore:
    def __init__(self, **flags):
        self.groups, self.flags = {}, flags

    def get_or_create_feature_group(self, name, version, description, primary_key, event_time,
                                    online_enabled=False, time_travel_format=None, **kwargs):
        key = (name, version)
        if key not in self.groups:
            self.groups[key] = FakeFeatureGroup(name, primary_key, event_time, **self.flags)
        return self.groups[key]

    def get_feature_group(self, name, version=1):
        return self.groups.get((name, version))


class FakeProject:
    def __init__(self, **flags):
        self.fs = FakeFeatureStore(**flags)
        self.mr = FakeModelRegistry()

    def get_feature_store(self): return self.fs
    def get_model_registry(self): return self.mr


class FakeModel:
    def __init__(self, name, version, metrics):
        self.name, self.version, self.training_metrics = name, version, metrics
        self.saved_files = []


class FakeModelRegistry:
    def __init__(self):
        self.models = {}
        self.python = self

    def create_model(self, name, metrics=None, description=None, **kw):
        outer = self
        version = len(self.models.get(name, [])) + 1
        m = FakeModel(name, version, metrics or {})
        def save(path):
            import os
            m.saved_files = sorted(os.listdir(path))
            outer.models.setdefault(name, []).append(m)
            return m
        m.save = save
        return m

    def get_models(self, name):
        return list(self.models.get(name, []))

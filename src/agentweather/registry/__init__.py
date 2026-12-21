"""Model registry utilities: metadata, a local registry and the Hopsworks Model Registry wrapper."""
from agentweather.registry.local_registry import LocalModelRegistry, ModelRegistry, RegisteredModel
from agentweather.registry.metadata import METADATA_FILE, ModelMetadata

__all__ = ["LocalModelRegistry", "ModelRegistry", "RegisteredModel", "ModelMetadata", "METADATA_FILE"]

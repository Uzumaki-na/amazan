"""EncoderPort — abstract interface for text and image encoding."""

from abc import ABC, abstractmethod


class EncoderPort(ABC):
    """Port for encoding queries into embedding vectors.

    Implementations: BGE-M3 (text), CLIP ViT-B/16 (image).
    A single port covers both modalities per AD-3.
    """

    @abstractmethod
    async def encode_text(self, text: str) -> list[float]:
        """Encode a free-text query into a dense vector.

        Args:
            text: The query string (e.g. "walnut armchair mid-century").

        Returns:
            Dense embedding vector (1024-d for BGE-M3).
        """
        ...

    @abstractmethod
    async def encode_image(self, image_bytes: bytes) -> list[float]:
        """Encode raw image bytes into a dense vector.

        Args:
            image_bytes: JPEG/PNG/WEBP bytes.

        Returns:
            Dense embedding vector (512-d for CLIP ViT-B/16).
        """
        ...

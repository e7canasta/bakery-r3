"""Bakery Engine Pool - Shared inference execution slots."""

from bakery_engine_pool.openvino_pool import OpenVINOPool
from bakery_engine_pool.openvino_slot import OpenVINOSlot

__all__ = ["OpenVINOPool", "OpenVINOSlot"]

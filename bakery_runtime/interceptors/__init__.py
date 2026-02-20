"""
bakery_runtime.interceptors — Stage interceptor protocol and chain.

This package owns:
- StageInterceptor protocol (cross-cutting concern contract)
- InterceptorContext (per-frame shared state)
- InterceptorChain (registration and execution)
- NoOpInterceptor (reference implementation)
"""

from bakery_runtime.interceptors.protocol import (
    StageInterceptor,
    InterceptorContext,
)
from bakery_runtime.interceptors.chain import InterceptorChain
from bakery_runtime.interceptors.noop import NoOpInterceptor

__all__ = [
    "StageInterceptor",
    "InterceptorContext",
    "InterceptorChain",
    "NoOpInterceptor",
]

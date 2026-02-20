"""
Backward-compatibility shim — canonical location: bakery_runtime.interceptors
"""
# ruff: noqa: F401
from bakery_runtime.interceptors.protocol import StageInterceptor, InterceptorContext
from bakery_runtime.interceptors.chain import InterceptorChain
from bakery_runtime.interceptors.noop import NoOpInterceptor

__all__ = [
    "StageInterceptor",
    "InterceptorContext",
    "InterceptorChain",
    "NoOpInterceptor",
]

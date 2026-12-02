"""Scan readers: a namespace's documents as Arrow record batches, in id order."""

from __future__ import annotations

from types import TracebackType
from typing import Any

from itzma import _itzma

MAX_BATCH_ROWS = 65_536
"""The most rows a scan batch may hold (the core's ``MAX_SCAN_BATCH_ROWS``)."""


class ScanReader:
    """The batches of ``Namespace.scan``, in id order.

    Iterate it for record batches (anything that takes ``__arrow_c_array__``
    reads them: ``pyarrow.record_batch``, ``polars.DataFrame``), or hand the
    whole reader to pyarrow or Polars through ``__arrow_c_stream__``. Each
    wait releases the GIL. Close it, or leave a ``with`` block, to stop the
    reads still running.
    """

    def __init__(self, data: _itzma.ScanReader) -> None:
        self._data = data

    @property
    def schema(self) -> Any:
        """The batches' Arrow schema (``__arrow_c_schema__``)."""
        return self._data.schema

    def __iter__(self) -> ScanReader:
        return self

    def __next__(self) -> Any:
        batch = self._data.next_batch()
        if batch is None:
            raise StopIteration
        return batch

    def __arrow_c_stream__(self, requested_schema: object | None = None) -> object:
        return self._data.to_stream().__arrow_c_stream__(requested_schema)

    def to_arrow(self) -> Any:
        """The rest of the scan as a ``pyarrow.Table``. Needs pyarrow."""
        import pyarrow as pa

        return pa.table(self)

    def to_polars(self) -> Any:
        """The rest of the scan as a ``polars.DataFrame``. Needs polars."""
        import polars as pl

        return pl.DataFrame(self)

    def close(self) -> None:
        """Stop the scan and the reads it still has running."""
        self._data.close()

    def __enter__(self) -> ScanReader:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


class AsyncScanReader:
    """The batches of ``AsyncNamespace.scan``, for ``async for``."""

    def __init__(self, data: _itzma.ScanReader) -> None:
        self._data = data

    @property
    def schema(self) -> Any:
        """The batches' Arrow schema (``__arrow_c_schema__``)."""
        return self._data.schema

    def __aiter__(self) -> AsyncScanReader:
        return self

    async def __anext__(self) -> Any:
        batch = await self._data.next_batch_async()
        if batch is None:
            raise StopAsyncIteration
        return batch

    async def aclose(self) -> None:
        """Stop the scan and the reads it still has running."""
        self._data.close()

    async def __aenter__(self) -> AsyncScanReader:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

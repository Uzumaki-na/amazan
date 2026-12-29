"""Stream the catalog into a local BM25 index. No external service required."""

import sqlite3
from contextlib import closing
from pathlib import Path

import polars as pl

from core.lexical import DEFAULT_INDEX


def build(source: Path, target: Path):
    tmp = target.with_suffix(".building.sqlite")
    with closing(sqlite3.connect(tmp)) as db:
        db.execute("DROP TABLE IF EXISTS titles")
        db.execute("CREATE VIRTUAL TABLE titles USING fts5(asin UNINDEXED,title)")
        rows = pl.scan_parquet(source).select("asin", "title").drop_nulls()
        count = 0
        for frame in rows.collect_batches(chunk_size=32768):
            db.executemany("INSERT INTO titles VALUES(?,?)", frame.iter_rows())
            count += frame.height
        if not count:
            raise ValueError("No titles")
        db.execute("INSERT INTO titles(titles) VALUES('optimize')")
        db.execute("INSERT INTO titles(titles) VALUES('integrity-check')")
        db.commit()
    tmp.replace(target)
    return count


if __name__ == "__main__":
    print(build(DEFAULT_INDEX.with_name("enriched.parquet"), DEFAULT_INDEX), "titles indexed")

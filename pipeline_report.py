# pipeline_report.py
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, Iterable, Dict, Any, Optional
from pathlib import Path
import argparse
import json
import pandas as pd


# ---------- Contracts ----------
class SalesReader(Protocol):
    def read(self) -> pd.DataFrame: ...


class DataFrameFilter(Protocol):
    def apply(self, df: pd.DataFrame) -> pd.DataFrame: ...


class Metric(Protocol):
    def compute(self, df: pd.DataFrame) -> Dict[str, Any]: ...


class ReportWriter(Protocol):
    def write(self, report: Dict[str, Any]) -> None: ...


# ---------- Filters ----------
@dataclass(frozen=True)
class BetweenDates(DataFrameFilter):
    column: str = "date"
    start: Optional[pd.Timestamp] = None
    end: Optional[pd.Timestamp] = None

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df
        if self.start is not None:
            out = out[out[self.column] >= self.start]
        if self.end is not None:
            out = out[out[self.column] <= self.end]
        return out


# ---------- Utilities ----------
def _round2(x: float) -> float:
    return float(round(float(x or 0.0), 2))

def _col(df: pd.DataFrame, name: str) -> pd.Series:
    return df[name] if name in df.columns else pd.Series(dtype=float)


# ---------- Reader ----------
@dataclass(frozen=True)
class CsvSalesReader:
    path: str
    date_cols: tuple[str, ...] = ("date",)

    def read(self) -> pd.DataFrame:
        return pd.read_csv(self.path, parse_dates=list(self.date_cols))


# ---------- Metrics (your exact semantics) ----------
@dataclass(frozen=True)
class CustomerCountMetric:
    name_col: str = "name"
    def compute(self, df: pd.DataFrame) -> Dict[str, Any]:
        s = df[self.name_col] if self.name_col in df.columns else pd.Series(dtype=object)
        return {"number_of_customers": int(s.nunique(dropna=True))}

@dataclass(frozen=True)
class AverageOrderValuePreTaxMetric:
    price_col: str = "price"
    def compute(self, df: pd.DataFrame) -> Dict[str, Any]:
        s = _col(df, self.price_col).astype(float)
        sales = s[s > 0].dropna()
        avg = sales.mean() if not sales.empty else 0.0
        return {"average_order_value (pre-tax)": _round2(avg)}

@dataclass(frozen=True)
class ReturnPercentageMetric:
    price_col: str = "price"
    def compute(self, df: pd.DataFrame) -> Dict[str, Any]:
        s = _col(df, self.price_col).astype(float).dropna()
        total = len(s)
        pct = (len(s[s < 0]) / total * 100.0) if total > 0 else 0.0
        return {"percentage_of_returns": _round2(pct)}

@dataclass(frozen=True)
class TotalSalesPreTaxMetric:
    price_col: str = "price"
    def compute(self, df: pd.DataFrame) -> Dict[str, Any]:
        s = _col(df, self.price_col).astype(float).dropna()
        return {"total_sales_in_period (pre-tax)": _round2(s.sum())}


# ---------- Writer ----------
@dataclass(frozen=True)
class JSONReportWriter:
    output_path: str
    def write(self, report: Dict[str, Any]) -> None:
        Path(self.output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(self.output_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)


# ---------- Orchestrator (builds JSON in the exact order) ----------
@dataclass
class SalesReportGenerator:
    reader: SalesReader
    filters: Iterable[DataFrameFilter] = field(default_factory=tuple)
    metrics: Iterable[Metric] = field(default_factory=tuple)
    writer: Optional[ReportWriter] = None
    start: Optional[pd.Timestamp] = None
    end: Optional[pd.Timestamp] = None

    def generate(self) -> Dict[str, Any]:
        df = self.reader.read()
        for f in self.filters:
            df = f.apply(df)

        # Build in the requested order (dict preserves insertion order in Py3.7+)
        report: Dict[str, Any] = {}
        for m in self.metrics:
            report.update(m.compute(df))  # metrics produce the first 4 keys (in order)

        report["report_start"] = None if self.start is None else self.start.date().isoformat()
        report["report_end"]   = None if self.end   is None else self.end.date().isoformat()

        if self.writer:
            self.writer.write(report)
        return report


# ---------- CLI ----------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sales report with ordered JSON keys.")
    p.add_argument("--input", required=True, help="Path to input CSV (e.g., sales_data.csv).")
    p.add_argument("--output", required=True, help="Path to output JSON (e.g., report.json).")
    p.add_argument("--start", required=True, help="YYYY-MM-DD")
    p.add_argument("--end", required=True, help="YYYY-MM-DD")
    p.add_argument("--date-col", default="date")
    p.add_argument("--price-col", default="price")
    p.add_argument("--name-col", default="name")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    start = pd.to_datetime(args.start) if args.start else None
    end   = pd.to_datetime(args.end)   if args.end   else None

    reader = CsvSalesReader(args.input, date_cols=(args.date_col,))
    filters = [BetweenDates(column=args.date_col, start=start, end=end)]

    metrics: list[Metric] = [
        CustomerCountMetric(name_col=args.name_col),
        AverageOrderValuePreTaxMetric(price_col=args.price_col),
        ReturnPercentageMetric(price_col=args.price_col),
        TotalSalesPreTaxMetric(price_col=args.price_col),
    ]

    writer = JSONReportWriter(args.output)
    gen = SalesReportGenerator(
        reader=reader,
        filters=filters,
        metrics=metrics,
        writer=writer,
        start=start,
        end=end,
    )

    report = gen.generate()
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

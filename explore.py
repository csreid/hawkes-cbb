import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
	from hawkes_cbb.data import scan_pbp

	raw = scan_pbp([2025])
	raw.group_by("type_text").len().sort("len", descending=True).collect()
	return


@app.cell
def _():
	import polars as pl
	from hawkes_cbb.preprocess import load_dataset

	d = load_dataset()

	d.events.filter(pl.col("margin").abs() > 100)  # check the +106 margin
	return


@app.cell
def _():
	return


if __name__ == "__main__":
	app.run()

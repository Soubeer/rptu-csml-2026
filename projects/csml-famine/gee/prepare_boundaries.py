from pathlib import Path
import tempfile
import zipfile
import geopandas as gpd

ROOT = Path(__file__).resolve().parents[1]
SHP = ROOT / "data" / "raw" / "boundaries" / "FEWS_Admin_LZ_v3.shp"
OUT_ZIP = ROOT / "gee" / "fews_districts_simplified.zip"

def main():
    assert SHP.exists(), f"Missing {SHP}; download FEWS NET Admin Boundaries first."
    g = gpd.read_file(SHP)[["admin_code", "geometry"]].to_crs("EPSG:4326")
    g["admin_code"] = g["admin_code"].astype("int64")
    g["geometry"] = g["geometry"].simplify(0.01, preserve_topology=True)
    OUT_ZIP.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        out_shp = Path(td) / "fews_districts_simplified.shp"
        g.to_file(out_shp)
        with zipfile.ZipFile(OUT_ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in Path(td).iterdir():
                zf.write(p, arcname=p.name)
    print(f"Wrote {OUT_ZIP} ({OUT_ZIP.stat().st_size / 1e6:.2f} MB) with {len(g):,} districts")

if __name__ == "__main__":
    main()

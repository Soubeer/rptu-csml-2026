import argparse
import ee

p = argparse.ArgumentParser()
p.add_argument("--asset", required=True)
p.add_argument("--project", required=True)
p.add_argument("--first_year", type=int, default=2002)
p.add_argument("--last_year", type=int, default=2026)
args = p.parse_args()

ee.Initialize(project=args.project)
districts = ee.FeatureCollection(args.asset).select(["admin_code"])
modis = ee.ImageCollection("MODIS/061/MOD13A3").select("NDVI")

def month_table(img):
    date = ee.Date(img.get("system:time_start"))
    stats = img.multiply(0.0001).rename("ndvi").reduceRegions(
        collection=districts, reducer=ee.Reducer.mean(), scale=1000, tileScale=4)
    return stats.map(lambda f: ee.Feature(None, {"admin_code": f.get("admin_code"),
                                                 "date": date.format("YYYY-MM-01"),
                                                 "ndvi": f.get("mean")}))

for y in range(args.first_year, args.last_year + 1):
    table = ee.FeatureCollection(modis.filterDate(f"{y}-01-01", f"{y + 1}-01-01").map(month_table)).flatten()
    ee.batch.Export.table.toDrive(collection=table, description=f"ndvi_{y}", folder="csml_ndvi",
                                  fileNamePrefix=f"ndvi_{y}", fileFormat="CSV",
                                  selectors=["admin_code", "date", "ndvi"]).start()
    print("started export", y)
print("Watch progress at https://code.earthengine.google.com/tasks")

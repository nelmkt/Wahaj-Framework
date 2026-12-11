// Wahaj stage 1 (satellite panel) for other cities: summer land surface temperature.
// Descriptive only: no matching, model or gate has been run for these cities.
// Each city: its urban area, taken as the GHSL 2020 urban-centre polygon (SMOD >= 30) that contains the city centre.
// Landsat 8 and 9, June to September 2023 to 2025. The demo shows an average only where the class covers enough
// area (low vegetation >= 20,000 pixels, dense vegetation >= 2,000, water >= 10,000 and cooler than low vegetation).
var cities = [['Jeddah', 39.17, 21.54], ['Riyadh', 46.68, 24.71], ['Dubai', 55.30, 25.20], ['Cairo', 31.24, 30.05],
              ['Busan', 129.06, 35.17], ['Tokyo', 139.75, 35.68], ['Phoenix', -112.07, 33.45], ['Madrid', -3.70, 40.42],
              ['New York', -73.99, 40.73], ['Los Angeles', -118.25, 34.05], ['Houston', -95.37, 29.76],
              ['Chicago', -87.63, 41.88], ['Miami', -80.19, 25.77], ['Paris', 2.35, 48.86], ['London', -0.13, 51.51],
              ['Berlin', 13.40, 52.52], ['Rome', 12.50, 41.90], ['Athens', 23.73, 37.98], ['Taipei', 121.56, 25.04],
              ['Kaohsiung', 120.30, 22.63]];
// New York: no GHSL urban-centre polygon contains the centre point, so a 20 km radius around it is used instead.
var smod = ee.Image('JRC/GHSL/P2023A/GHS_SMOD/2020').select('smod_code');
function prep(img) {
  var qa = img.select('QA_PIXEL');
  var clear = qa.bitwiseAnd(1 << 1).eq(0).and(qa.bitwiseAnd(1 << 3).eq(0)).and(qa.bitwiseAnd(1 << 4).eq(0));
  var lst = img.select('ST_B10').multiply(0.00341802).add(149.0).subtract(273.15).rename('LST');
  var sr = img.select(['SR_B4', 'SR_B5']).multiply(0.0000275).add(-0.2);
  return lst.addBands(sr.normalizedDifference(['SR_B5', 'SR_B4']).rename('NDVI')).updateMask(clear);
}
var pal = ['313695', '4575b4', '74add1', 'abd9e9', 'fee090', 'fdae61', 'f46d43', 'd73027', 'a50026'];
cities.forEach(function (c) {
  var pt = ee.Geometry.Point([c[1], c[2]]);
  var urban = smod.gte(30).selfMask().reduceToVectors({geometry: pt.buffer(60000), scale: 1000,
    geometryType: 'polygon', eightConnected: true, maxPixels: 1e9});
  var hit = urban.filterBounds(pt.buffer(3000));
  var geom = ee.Geometry(ee.Algorithms.If(hit.size().gt(0), ee.Feature(hit.first()).geometry().simplify(200), pt.buffer(20000)));
  var col = ee.ImageCollection('LANDSAT/LC08/C02/T1_L2').merge(ee.ImageCollection('LANDSAT/LC09/C02/T1_L2'))
    .filterBounds(geom).filter(ee.Filter.calendarRange(2023, 2025, 'year'))
    .filter(ee.Filter.calendarRange(6, 9, 'month')).filter(ee.Filter.lt('CLOUD_COVER', 60)).map(prep);
  var comp = col.median().clip(geom), nd = comp.select('NDVI');
  var mean = function (m) {
    return comp.select('LST').updateMask(m).reduceRegion({reducer: ee.Reducer.mean().combine(ee.Reducer.count(), '', true),
      geometry: geom, scale: 30, maxPixels: 1e10, tileScale: 4});
  };
  print(c[0], 'scenes', col.size(), 'low vegetation', mean(nd.gt(0).and(nd.lt(0.2))),
        'dense vegetation', mean(nd.gt(0.6)), 'water', mean(nd.lt(0)));
  Map.addLayer(comp.select('LST'), {min: 25, max: 55, palette: pal}, c[0] + ' summer LST (C)', false);
});

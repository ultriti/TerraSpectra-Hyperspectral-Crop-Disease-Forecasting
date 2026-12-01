import { useEffect, useMemo, useRef, useState } from "react";
import Map, { Layer, NavigationControl, Source } from "react-map-gl/mapbox";
import "mapbox-gl/dist/mapbox-gl.css";

const MAP_TOKEN =
  import.meta.env.VITE_MAPBOX_TOKEN ||
  import.meta.env.VITE_MAPBOX_ACCESS_TOKEN ||
  "pk.eyJ1IjoiZXhhbXBsZS1tYXAiLCJhIjoiY2x3eGV4YW1wbGUwMDAwMDAwMDAwMDAwIn0.placeholder";

const SATELLITE_STYLE = {
  version: 8,
  sources: {
    satellite: {
      type: "raster",
      tiles: [
        "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
      ],
      tileSize: 256,
      attribution: "© Esri, Maxar, Earthstar Geographics",
      maxzoom: 19,
    },
  },
  layers: [
    {
      id: "satellite-imagery",
      type: "raster",
      source: "satellite",
      minzoom: 0,
      maxzoom: 22,
    },
  ],
};

function getGeoJSONBounds(geojson) {
  const coordinates = [];
  const collect = (value) => {
    if (!Array.isArray(value)) return;
    if (typeof value[0] === "number" && typeof value[1] === "number") {
      coordinates.push(value);
      return;
    }
    value.forEach(collect);
  };
  const geometries =
    geojson?.type === "FeatureCollection"
      ? geojson.features?.map((feature) => feature.geometry)
      : [geojson?.type === "Feature" ? geojson.geometry : geojson];
  geometries?.forEach((geometry) => collect(geometry?.coordinates));
  if (coordinates.length === 0) return null;

  const bounds = [
    [Infinity, Infinity],
    [-Infinity, -Infinity],
  ];
  coordinates.forEach(([longitude, latitude]) => {
    bounds[0][0] = Math.min(bounds[0][0], longitude);
    bounds[0][1] = Math.min(bounds[0][1], latitude);
    bounds[1][0] = Math.max(bounds[1][0], longitude);
    bounds[1][1] = Math.max(bounds[1][1], latitude);
  });
  return bounds;
}

export default function StressPredictionMap({ selectedFarmGeoJSON, predictionOverlay }) {
  const mapRef = useRef(null);
  const [mapLoaded, setMapLoaded] = useState(false);
  const initialBounds = useMemo(
    () => getGeoJSONBounds(selectedFarmGeoJSON),
    [selectedFarmGeoJSON]
  );

  useEffect(() => {
    if (mapLoaded && initialBounds) {
      mapRef.current?.fitBounds(initialBounds, {
        padding: 64,
        maxZoom: 18,
        duration: 800,
      });
    }
  }, [mapLoaded, initialBounds]);

  const overlayCoordinates = predictionOverlay?.bounds
    ? [
        [predictionOverlay.bounds[0], predictionOverlay.bounds[3]],
        [predictionOverlay.bounds[2], predictionOverlay.bounds[3]],
        [predictionOverlay.bounds[2], predictionOverlay.bounds[1]],
        [predictionOverlay.bounds[0], predictionOverlay.bounds[1]],
      ]
    : null;

  return (
    <Map
      ref={mapRef}
      initialViewState={{
        longitude: 0,
        latitude: 20,
        zoom: 3,
      }}
      mapStyle={SATELLITE_STYLE}
      mapboxAccessToken={MAP_TOKEN}
      onLoad={() => setMapLoaded(true)}
      style={{ width: "100%", height: "100%" }}
      attributionControl
      dragPan
      scrollZoom
    >
      <NavigationControl position="top-right" />
      {predictionOverlay?.image_data && overlayCoordinates && (
        <Source
          id="stress-prediction-raster"
          type="image"
          url={predictionOverlay.image_data}
          coordinates={overlayCoordinates}
        >
          <Layer
            id="stress-prediction-layer"
            type="raster"
            paint={{ "raster-opacity": 0.78 }}
          />
        </Source>
      )}
      {selectedFarmGeoJSON && (
        <Source id="selected-farm-boundary" type="geojson" data={selectedFarmGeoJSON}>
          <Layer
            id="selected-farm-fill"
            type="fill"
            paint={{ "fill-color": "#10b981", "fill-opacity": 0.05 }}
          />
          <Layer
            id="selected-farm-outline"
            type="line"
            paint={{ "line-color": "#10b981", "line-width": 2.5 }}
          />
        </Source>
      )}
    </Map>
  );
}

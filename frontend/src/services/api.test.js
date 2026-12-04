// Runtime validation coverage for the Sentinel-2 inference API flow.
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  API_BASE_URL,
  fetchCropModels,
  runSentinel2ScenePrediction,
} from "./api";

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("Sentinel-2 inference API", () => {
  it("loads crop model readiness from the dedicated endpoint", async () => {
    const models = [{ id: "sentinel2", ready: false }];
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ models }),
    });
    vi.stubGlobal("fetch", fetchMock);

    await expect(fetchCropModels()).resolves.toEqual({
      success: true,
      data: { models },
      error: null,
    });
    expect(fetchMock).toHaveBeenCalledWith(
      `${API_BASE_URL}/api/crop-models`,
      {},
    );
  });

  it("posts scene, mask, farm boundary, metadata, and mask type", async () => {
    const response = { summary: { total_pixels: 12 } };
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => response,
    });
    vi.stubGlobal("fetch", fetchMock);

    const result = await runSentinel2ScenePrediction("random_forest", {
      sceneFile: new File(["scene"], "scene.tif", { type: "image/tiff" }),
      cloudMaskFile: new File(["mask"], "mask.tif", { type: "image/tiff" }),
      farmBoundaryFile: new File(["boundary"], "farm.geojson", {
        type: "application/geo+json",
      }),
      metadataXmlFile: new File(["metadata"], "metadata.xml", {
        type: "application/xml",
      }),
      cloudType: "SCL",
    });

    expect(result).toEqual({ success: true, data: response, error: null });
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, options] = fetchMock.mock.calls[0];
    expect(url).toBe(
      `${API_BASE_URL}/api/crop-models/sentinel2/random_forest/predict-scene`,
    );
    expect(options.method).toBe("POST");
    expect(options.body.get("scene_file").name).toBe("scene.tif");
    expect(options.body.get("cloud_mask_file").name).toBe("mask.tif");
    expect(options.body.get("farm_boundary_file").name).toBe("farm.geojson");
    expect(options.body.get("metadata_xml_file").name).toBe("metadata.xml");
    expect(options.body.get("cloud_type")).toBe("SCL");
  });

  it("surfaces backend errors without returning a successful prediction", async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: false,
      status: 503,
      json: async () => ({ detail: "No verified checkpoint is installed." }),
    });
    vi.stubGlobal("fetch", fetchMock);

    await expect(
      runSentinel2ScenePrediction("random_forest", {
        sceneFile: new File(["scene"], "scene.tif"),
        cloudMaskFile: new File(["mask"], "mask.tif"),
        farmBoundaryFile: new File(["boundary"], "farm.geojson"),
        metadataXmlFile: new File(["metadata"], "metadata.xml"),
        cloudType: "SCL",
      }),
    ).resolves.toEqual({
      success: false,
      data: null,
      error: "No verified checkpoint is installed.",
    });
  });
});

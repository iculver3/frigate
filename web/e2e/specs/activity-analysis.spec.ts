import { readFileSync } from "node:fs";
import { test, expect } from "../fixtures/frigate-test";
import { BASE_CONFIG } from "../fixtures/mock-data/config";

const v1 = JSON.parse(
  readFileSync(
    new URL(
      "../../../frigate/test/fixtures/activity_analysis/v1.json",
      import.meta.url,
    ),
    "utf8",
  ),
);
const jobs = "**/api/activity-analysis/jobs";

test.describe("Offline clip analysis @mobile", () => {
  test("uploads, polls after refresh, shows independent results, and deletes", async ({
    frigateApp,
  }) => {
    const { page } = frigateApp;
    let complete = false;
    await page.route("**/api/config", (route) =>
      route.fulfill({ json: { ...BASE_CONFIG, cameras: {} } }),
    );
    let accept!: () => void;
    const pendingUpload = new Promise<void>((resolve) => {
      accept = resolve;
    });
    await page.route(jobs, async (route) => {
      expect(route.request().method()).toBe("POST");
      expect(route.request().headers()["content-type"]).toContain(
        "multipart/form-data",
      );
      await pendingUpload;
      return route.fulfill({ status: 202, json: v1.accepted });
    });
    await page.route(`${jobs}/${v1.accepted.id}`, (route) =>
      route.request().method() === "DELETE"
        ? route.fulfill({ status: 204 })
        : route.fulfill({
            json: complete
              ? v1.result
              : { ...v1.result, status: "running", progress_percent: 24 },
          }),
    );
    await frigateApp.goto("/activity-analysis");
    await page.getByLabel("Choose a local video").setInputFiles({
      name: "synthetic.mp4",
      mimeType: "video/mp4",
      buffer: Buffer.from("synthetic input for mocked upload"),
    });
    await page.getByRole("button", { name: "Upload and analyze" }).click();
    await expect(page.getByText(/Uploading: \d+%/)).toBeVisible();
    accept();
    await expect(page.getByText("Analysis: 24%")).toBeVisible();
    await expect(page).toHaveURL(/job=synthetic-job/);
    complete = true;
    await page.reload();
    await expect(
      page.getByText("Possible slip: Classifier not validated"),
    ).toBeVisible();
    await expect(page.getByText(/Person person-1, onset 0.20 s/)).toBeVisible();
    await expect(page.getByText("Object detector did not run.")).toBeVisible();
    await page.getByRole("button", { name: "Delete job and results" }).click();
    await expect(page.getByLabel("Choose a local video")).toBeVisible();
  });

  test("cancels an active job and explains an invalid clip", async ({
    frigateApp,
  }) => {
    const { page } = frigateApp;
    let status = "running";
    await page.route(`${jobs}/synthetic-job`, (route) =>
      route.fulfill({
        json: {
          ...v1.result,
          status,
          error_code: status === "failed" ? "invalid_media" : null,
        },
      }),
    );
    await page.route(`${jobs}/synthetic-job/cancel`, (route) => {
      status = "cancelled";
      return route.fulfill({ status: 202, json: { ...v1.result, status } });
    });
    await frigateApp.goto("/activity-analysis?job=synthetic-job");
    await page.getByRole("button", { name: "Cancel analysis" }).click();
    await expect(page.getByText("Analysis cancelled")).toBeVisible();
    status = "failed";
    await page.reload();
    await expect(page.getByRole("alert")).toContainText("invalid, unsupported");
  });

  test("separates sampled object counts from an experimental fall review candidate", async ({
    frigateApp,
  }) => {
    const { page } = frigateApp;
    const result = {
      ...v1.result,
      incidents: [],
      classifiers: [{ ...v1.result.classifiers[0], verdict: "unvalidated" }],
      objects: {
        detector_ran: true,
        sampled_frames: 6,
        truncated: false,
        labels: [
          {
            label: "car",
            detections: 4,
            max_confidence: 0.92,
            first_s: 0.2,
            last_s: 1.0,
          },
        ],
      },
    };
    await page.route(`${jobs}/synthetic-job`, (route) =>
      route.fulfill({ json: result }),
    );
    await frigateApp.goto("/activity-analysis?job=synthetic-job");
    await expect(
      page.getByText("Frames checked: 6.", { exact: false }),
    ).toContainText("not unique objects");
    await expect(
      page
        .getByRole("listitem")
        .filter({ hasText: "Highest detector confidence" }),
    ).toContainText(
      "Car: Detections: 4. Highest detector confidence: 0.92. First seen at 0.20 s, last seen at 1.00 s.",
    );
    await expect(
      page.getByText("Experimental review candidate", { exact: false }),
    ).toContainText("This is not a detected incident.");
    result.objects.labels = [];
    await page.reload();
    await expect(
      page.getByText("No objects met the detector threshold on these frames."),
    ).toBeVisible();
  });

  test("does not offer uploads on the internal anonymous admin port", async ({
    frigateApp,
  }) => {
    const { page } = frigateApp;
    await page.route("**/api/profile", (route) =>
      route.fulfill({
        json: { username: "anonymous", role: "admin", allowed_cameras: [] },
      }),
    );
    await frigateApp.goto("/activity-analysis");
    await expect(page.getByRole("alert")).toContainText(
      "signed-in administrator",
    );
    await expect(page.getByLabel("Choose a local video")).not.toBeVisible();
  });
});

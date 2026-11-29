import { test, expect } from "../../fixtures/frigate-test";

const url = "/settings?page=cameraClock&camera=front_door";
const manual = {
  mode: "manual",
  utc: "2026-07-01T10:15:30-04:00",
  ntp_server: null,
};
const ntp = { mode: "ntp", utc: null, ntp_server: "time.example.org" };

test.use({ timezoneId: "America/New_York" });

test.beforeEach(async ({ frigateApp }) => {
  await frigateApp.page.route("**/api/config/raw_paths", (route) =>
    route.fulfill({ json: { go2rtc: { streams: {} } } }),
  );
});

test("manual UTC edits survive refresh and only apply on submit @mobile", async ({
  frigateApp: app,
}) => {
  const { page } = app;
  let reads = 0;
  const writes: unknown[] = [];
  await page.route("**/api/front_door/clock", (route) => {
    if (route.request().method() === "PUT") {
      writes.push(route.request().postDataJSON());
      return route.fulfill({
        json: { ...manual, utc: "2026-07-02T06:05:05Z" },
      });
    }
    return route.fulfill({
      json: reads++ === 0 ? manual : { ...manual, utc: "2026-07-01T16:00:01Z" },
    });
  });
  await app.goto(url);
  const field = page.getByLabel("Manual date and time (UTC)");
  const apply = page.getByRole("button", { name: "Apply to camera" });
  await expect(field).toHaveValue("2026-07-01T14:15:30");
  await expect(apply).toBeDisabled();
  await field.fill("2026-07-02T06:05:04");
  await page.getByRole("button", { name: "Refresh camera clock" }).click();
  await expect(page.getByText("2026-07-01 16:00:01")).toBeVisible();
  await expect(field).toHaveValue("2026-07-02T06:05:04");
  expect(writes).toEqual([]);
  await apply.click();
  await expect(field).toHaveValue("2026-07-02T06:05:05");
  expect(writes).toEqual([{ mode: "manual", utc: "2026-07-02T06:05:04.000Z" }]);
  await expect(apply).toBeDisabled();
});

test("time zone changes display, not the camera, and local edits submit UTC @mobile", async ({
  frigateApp: app,
}) => {
  const { page } = app;
  const writes: unknown[] = [];
  await page.route("**/api/front_door/clock", (route) => {
    if (route.request().method() === "PUT") {
      const body = route.request().postDataJSON();
      writes.push(body);
      return route.fulfill({ json: { ...manual, utc: body.utc } });
    }
    return route.fulfill({ json: { ...manual, utc: "2026-07-01T03:15:30Z" } });
  });
  await app.goto(url);
  const zone = page.getByRole("combobox", { name: "Time zone" });
  await zone.selectOption("America/Los_Angeles");
  await expect(page.getByText("2026-06-30 20:15:30")).toBeVisible();
  const field = page.getByLabel("Manual date and time (America/Los_Angeles)");
  await expect(field).toHaveValue("2026-06-30T20:15:30");
  const apply = page.getByRole("button", { name: "Apply to camera" });
  await expect(apply).toBeDisabled();
  await app.goto(url);
  await expect(zone).toHaveValue("America/Los_Angeles");
  for (const wall of ["2026-03-08T02:30:00", "2026-11-01T01:30:00"]) {
    await field.fill(wall);
    await expect(field).toHaveAttribute("aria-invalid", "true");
    await expect(apply).toBeDisabled();
  }
  await field.fill("2026-12-15T23:30:05");
  await zone.selectOption("UTC");
  await expect(page.getByLabel("Manual date and time (UTC)")).toHaveValue(
    "2026-12-16T07:30:05",
  );
  await zone.selectOption("America/Los_Angeles");
  expect(writes).toEqual([]);
  await apply.click();
  await expect(page.getByText("2026-12-15 23:30:05")).toBeVisible();
  expect(writes).toEqual([{ mode: "manual", utc: "2026-12-16T07:30:05.000Z" }]);
});

test("switching cameras isolates drafts and submits only the selected camera's NTP server @mobile", async ({
  frigateApp: app,
}) => {
  const { page } = app;
  const writes: { camera: string; body: unknown }[] = [];
  await page.route("**/api/*/clock", (route) => {
    const camera = new URL(route.request().url()).pathname.split("/").at(-2)!;
    if (route.request().method() === "PUT") {
      const body = route.request().postDataJSON();
      writes.push({ camera, body });
      return route.fulfill({ json: { ...ntp, ntp_server: body.ntp_server } });
    }
    return route.fulfill({ json: camera === "front_door" ? manual : ntp });
  });
  await app.goto(url);
  await page.getByRole("radio", { name: "NTP" }).click();
  const server = page.getByRole("textbox", {
    name: "NTP hostname or IP address",
  });
  await server.fill("front.example.org");
  await page.getByRole("button", { name: "Select a camera" }).click();
  await page.getByRole("switch", { name: "Backyard" }).click();
  await expect(server).toHaveValue("time.example.org");
  await expect(page.getByText("Not reported", { exact: true })).toBeVisible();
  const apply = page.getByRole("button", { name: "Apply to camera" });
  await expect(apply).toBeDisabled();
  for (const invalid of [
    "https://time.example.org",
    "time.example.org:123",
    "999.999.999.999",
  ]) {
    await server.fill(invalid);
    await expect(server).toHaveAttribute("aria-invalid", "true");
    await expect(apply).toBeDisabled();
  }
  for (const valid of ["192.0.2.1", "2001:db8::1", "backyard.example.org"]) {
    await server.fill(valid);
    await expect(apply).toBeEnabled();
  }
  expect(writes).toEqual([]);
  await apply.click();
  await expect(
    page.getByText("backyard.example.org", { exact: true }),
  ).toBeVisible();
  expect(writes).toEqual([
    {
      camera: "backyard",
      body: { mode: "ntp", ntp_server: "backyard.example.org" },
    },
  ]);
  await expect(
    page.getByText(/does not confirm that the camera has synchronized/),
  ).toBeVisible();
});

test.describe("device failure", () => {
  test.use({
    expectedErrors: [
      /502 Bad Gateway.*\/api\/front_door\/clock$|Failed to load resource: the server responded with a status of 502/,
    ],
  });
  test("failed reads can be retried and failed writes retain the draft", async ({
    frigateApp: app,
  }) => {
    const { page } = app;
    let reads = 0;
    await page.route("**/api/front_door/clock", (route) => {
      if (route.request().method() === "GET" && reads++ > 0)
        return route.fulfill({ json: manual });
      return route.fulfill({ status: 502, json: {} });
    });
    await app.goto(url);
    await expect(
      page
        .getByRole("alert")
        .filter({ hasText: "Could not read the camera clock" }),
    ).toBeVisible();
    await page.getByRole("button", { name: "Refresh camera clock" }).click();
    await page.getByRole("radio", { name: "NTP" }).click();
    const server = page.getByRole("textbox", {
      name: "NTP hostname or IP address",
    });
    await server.fill("new.example.org");
    await page.getByRole("button", { name: "Apply to camera" }).click();
    await expect(
      page
        .getByRole("alert")
        .filter({ hasText: "Could not confirm the clock change" }),
    ).toBeVisible();
    await expect(server).toHaveValue("new.example.org");
  });
});

test("viewers cannot open the clock page via a deep link", async ({
  frigateApp: app,
}) => {
  const { page } = app;
  let requests = 0;
  await page.route("**/api/profile", (route) =>
    route.fulfill({ json: { username: "alex", role: "viewer" } }),
  );
  await page.route("**/api/*/clock", (route) => {
    requests++;
    return route.fulfill({ json: manual });
  });
  await app.goto(url);
  await expect(
    page.getByText("Live Dashboard", { exact: true }).first(),
  ).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Apply to camera" }),
  ).toHaveCount(0);
  expect(requests).toBe(0);
});

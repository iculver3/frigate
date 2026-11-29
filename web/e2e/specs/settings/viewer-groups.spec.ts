import { test, expect } from "../../fixtures/frigate-test";
import { configFactory } from "../../fixtures/mock-data/config";
import { LivePage } from "../../pages/live.page";

test("a revoked group or camera link cannot reopen a viewer's previous dashboard @mobile", async ({
  frigateApp: app,
}) => {
  const { page } = app;
  const config = configFactory();
  let revoked = false;
  await page.route("**/api/profile", (route) =>
    route.fulfill({
      json: {
        username: "alex",
        role: "viewer",
        allowed_cameras: revoked ? ["front_door"] : ["front_door", "backyard"],
      },
    }),
  );
  await page.route("**/api/config", (route) =>
    route.fulfill({
      json: {
        ...config,
        cameras: {
          front_door: config.cameras.front_door,
          ...(!revoked && { backyard: config.cameras.backyard }),
        },
        camera_groups: {
          entry: { cameras: ["front_door"], icon: "generic", order: 0 },
          ...(!revoked && {
            grounds: {
              cameras: ["front_door", "backyard"],
              icon: "generic",
              order: 1,
            },
          }),
        },
      },
    }),
  );
  const live = new LivePage(page, !app.isMobile);
  await app.goto("/?group=grounds");
  await expect(live.cameraCard("backyard").first()).toBeVisible();
  revoked = true;
  await page.reload();
  await app.goto("/?group=grounds#backyard");
  await expect(live.cameraCard("front_door").first()).toBeVisible();
  await expect(live.cameraCard("backyard")).toHaveCount(0);
  await expect(
    page.getByRole("button", { name: "Edit Camera Groups" }),
  ).toHaveCount(0);
  if (!app.isMobile) {
    const selector = page.getByRole("button", {
      name: "Camera Groups",
      exact: true,
    });
    await expect(selector).toHaveCount(1);
    await selector.hover();
    await expect(
      page.getByRole("tooltip").filter({ hasText: "entry" }),
    ).toBeVisible();
  }
});

test("admins can replace one viewer's groups without changing the role", async ({
  frigateApp,
}) => {
  const { page } = frigateApp;
  const config = configFactory();
  await page.route("**/api/config", (route) =>
    route.fulfill({
      json: {
        ...config,
        auth: { ...config.auth, roles: { viewer: [], admin: [] } },
        camera_groups: {
          Outside: { cameras: ["garage"], order: 0, icon: "generic" },
          Inside: { cameras: ["front_door"], order: 1, icon: "generic" },
        },
      },
    }),
  );
  await page.route("**/api/users", (route) =>
    route.fulfill({
      json: [
        { username: "alex", role: "viewer", camera_groups: ["Outside"] },
        { username: "sam", role: "viewer", camera_groups: [] },
      ],
    }),
  );
  await page.route("**/api/users/alex/role", (route) =>
    route.fulfill({ json: { success: true } }),
  );
  await frigateApp.goto("/settings?page=users");

  const openEditor = (username: string) =>
    page
      .getByRole("row")
      .filter({ has: page.getByText(username, { exact: true }) })
      .getByRole("button", { name: "Change user role" })
      .click();
  await openEditor("alex");
  const outside = page.getByRole("checkbox", { name: "Outside" });
  const inside = page.getByRole("checkbox", { name: "Inside" });
  await expect(outside).toBeChecked();
  await outside.click();
  await inside.click();
  const update = page.waitForRequest("**/api/users/alex/role");
  await page.getByRole("button", { name: "Save" }).click();
  expect((await update).postDataJSON()).toEqual({
    role: "viewer",
    camera_groups: ["Inside"],
  });
  await openEditor("sam");
  await expect(outside).not.toBeChecked();
  await expect(inside).not.toBeChecked();
});

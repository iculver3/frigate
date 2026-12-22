/**
 * Live page tests -- CRITICAL tier.
 *
 * Dashboard grid, single-camera controls, feature toggles (with WS
 * frame assertions), context menu, birdseye, and mobile layout.
 * Also absorbs the PTZ preset-dropdown regression tests from the
 * now-deleted ptz-overlay.spec.ts.
 */

import { test, expect, type FrigateApp } from "../fixtures/frigate-test";
import { LivePage } from "../pages/live.page";
import { PLACEHOLDER_PNG } from "../helpers/api-mocker";
import {
  installWsFrameCapture,
  readWsFrames,
  waitForWsFrame,
} from "../helpers/ws-frames";
import {
  expectBodyInteractive,
  waitForBodyInteractive,
} from "../helpers/overlay-interaction";

const PTZ_CAMERA = "front_door";
const PRESET_NAMES = ["home", "driveway", "front_porch"];

test("live area zoom restores each previous crop @mobile", async ({
  frigateApp: app,
}) => {
  await app.page.route("**/api/backyard/body-mask.mjpeg", (route) =>
    route.fulfill({ contentType: "image/png", body: PLACEHOLDER_PNG }),
  );
  await app.goto("/#backyard");
  await app.page.getByRole("checkbox", { name: "Mask", exact: true }).check();
  const player = app.page.getByRole("img", {
    name: "Live view with person bodies masked",
  });
  await expect(player).toBeVisible();
  const zoomIn = app.page.getByRole("button", { name: "Zoom in on an area" });
  const undo = app.page.getByRole("button", {
    name: "Zoom out to the previous view",
  });
  if (app.isMobile) {
    await expect(zoomIn).toHaveCount(0);
    await expect(undo).toHaveCount(0);
    return;
  }
  const initial = await player.boundingBox();
  await expect(undo).toBeDisabled();
  async function select() {
    await zoomIn.click();
    const region = app.page.getByRole("region", { name: /drag a box/i });
    const box = (await region.boundingBox())!;
    await app.page.mouse.move(
      box.x + box.width * 0.75,
      box.y + box.height * 0.8,
    );
    await app.page.mouse.down();
    await app.page.mouse.move(
      box.x + box.width * 0.25,
      box.y + box.height * 0.3,
    );
    await app.page.mouse.up();
    await expect(region).toHaveCount(0);
  }
  await zoomIn.click();
  await app.page.keyboard.press("Escape");
  await expect(undo).toBeDisabled();
  await select();
  const first = await player.boundingBox();
  expect(first!.width / initial!.width).toBeCloseTo(2, 1);
  await select();
  expect((await player.boundingBox())!.width / first!.width).toBeCloseTo(2, 1);
  await undo.click();
  expect(await player.boundingBox()).toEqual(first);
  await undo.click();
  expect(await player.boundingBox()).toEqual(initial);
  await expect(undo).toBeDisabled();
});

test.describe("Live Dashboard @critical", () => {
  test("every configured camera renders on the dashboard", async ({
    frigateApp,
  }) => {
    await frigateApp.goto("/");
    const live = new LivePage(frigateApp.page, !frigateApp.isMobile);
    for (const cam of ["front_door", "backyard", "garage"]) {
      await expect(live.cameraCard(cam)).toBeVisible({ timeout: 10_000 });
    }
  });

  test("clicking a camera card opens the single-camera view via hash", async ({
    frigateApp,
  }) => {
    await frigateApp.goto("/");
    const live = new LivePage(frigateApp.page, !frigateApp.isMobile);
    await live.cameraCard("front_door").first().click({ timeout: 10_000 });
    await expect(frigateApp.page).toHaveURL(/#front_door/);
  });

  test("birdseye route renders without crash", async ({ frigateApp }) => {
    await frigateApp.goto("/#birdseye");
    await expect(frigateApp.page.locator("body")).toBeVisible();
    await expect(frigateApp.page.locator("#pageRoot")).toBeVisible();
  });

  test("empty group shows fallback content", async ({ frigateApp }) => {
    await frigateApp.page.goto("/?group=nonexistent");
    await frigateApp.page.waitForSelector("#pageRoot", { timeout: 10_000 });
    await expect(frigateApp.page.locator("#pageRoot")).toBeVisible();
  });
});

test.describe("Live Single Camera — desktop controls @critical", () => {
  test.skip(
    ({ frigateApp }) => frigateApp.isMobile,
    "Desktop-only header controls",
  );

  test("single-camera view shows Back and History buttons", async ({
    frigateApp,
  }) => {
    await frigateApp.goto("/#front_door");
    const live = new LivePage(frigateApp.page, true);
    await expect(live.backButton).toBeVisible({ timeout: 5_000 });
    await expect(live.historyButton).toBeVisible();
  });

  test("feature toggles render (at least 3)", async ({ frigateApp }) => {
    await frigateApp.goto("/#front_door");
    const live = new LivePage(frigateApp.page, true);
    // Wait for the single-camera header to render before counting toggles.
    await expect(live.backButton).toBeVisible({ timeout: 5_000 });
    await expect(live.featureToggles.first()).toBeVisible({ timeout: 5_000 });
    const count = await live.featureToggles.count();
    expect(count).toBeGreaterThanOrEqual(3);
  });

  test("clicking a feature toggle sends the matching WS frame", async ({
    frigateApp,
  }) => {
    await installWsFrameCapture(frigateApp.page);
    await frigateApp.goto("/#front_door");
    const live = new LivePage(frigateApp.page, true);
    // Wait for feature toggles to render (WS camera_activity must arrive first).
    await expect(live.activeFeatureToggles.first()).toBeVisible({
      timeout: 5_000,
    });
    const activeBefore = await live.activeFeatureToggles.count();
    expect(activeBefore).toBeGreaterThan(0);

    await live.activeFeatureToggles.first().click();

    // The toggle dispatches a frame on <camera>/<feature>/set — match on
    // front_door/ prefix + /set suffix (any feature).
    await waitForWsFrame(
      frigateApp.page,
      (frame) => frame.includes("front_door/") && frame.includes("/set"),
      {
        message:
          "feature toggle should dispatch a <camera>/<feature>/set frame",
      },
    );
  });

  test("keyboard shortcut f does not crash", async ({ frigateApp }) => {
    await frigateApp.goto("/");
    await frigateApp.page.keyboard.press("f");
    await expect(frigateApp.page.locator("body")).toBeVisible();
    // Note: headless Chromium rejects fullscreen requests without a user
    // gesture, so document.fullscreenElement cannot be asserted reliably
    // in e2e. We assert the keypress doesn't crash the app; real
    // fullscreen behavior is covered by manual testing.
  });

  test("settings gear opens a dropdown with Stream/Play menu items", async ({
    frigateApp,
  }) => {
    await frigateApp.goto("/#front_door");
    // Wait for the single-camera view to render — use the Back button
    // as a deterministic marker.
    const live = new LivePage(frigateApp.page, true);
    await expect(live.backButton).toBeVisible({ timeout: 10_000 });

    await frigateApp.page
      .getByRole("button", { name: "Streaming Settings", exact: true })
      .click();

    const menu = frigateApp.page
      .locator('[role="menu"], [data-radix-menu-content]')
      .first();
    await expect(menu).toBeVisible({ timeout: 3_000 });
    await frigateApp.page.keyboard.press("Escape");
    await expect(menu).not.toBeVisible({ timeout: 3_000 });
  });
});

test.describe("Live Context Menu (desktop) @critical", () => {
  test.skip(
    ({ frigateApp }) => frigateApp.isMobile,
    "Right-click is desktop-only",
  );

  test("right-click opens the context menu", async ({ frigateApp }) => {
    await frigateApp.goto("/");
    const live = new LivePage(frigateApp.page, true);
    const menu = await live.openContextMenuOn("front_door");
    await expect(menu).toBeVisible({ timeout: 5_000 });
  });

  test("context menu closes on Escape and leaves body interactive", async ({
    frigateApp,
  }) => {
    await frigateApp.goto("/");
    const live = new LivePage(frigateApp.page, true);
    const menu = await live.openContextMenuOn("front_door");
    await expect(menu).toBeVisible({ timeout: 5_000 });
    await frigateApp.page.keyboard.press("Escape");
    await expect(menu).not.toBeVisible();
    await waitForBodyInteractive(frigateApp.page);
    await expectBodyInteractive(frigateApp.page);
  });
});

test.describe("Amcrest ONVIF toolbar", () => {
  const name = "Pan, tilt, and zoom";

  async function open(
    app: FrigateApp,
    manufacturer: string | null,
    features: string[],
  ) {
    await app.api.install({
      config: { cameras: { [PTZ_CAMERA]: { onvif: { host: "10.0.0.50" } } } },
    });
    await app.page.route(`**/api/${PTZ_CAMERA}/ptz/info`, (route) =>
      route.fulfill({
        json: {
          name: PTZ_CAMERA,
          manufacturer,
          features,
          presets: PRESET_NAMES,
          profiles: [],
        },
      }),
    );
    await app.goto(`/#${PTZ_CAMERA}`);
    // The unchanged overlay confirms the camera's capabilities have arrived.
    await expect(
      app.page.getByRole("button", { name: /PTZ camera presets/i }),
    ).toBeVisible();
  }

  test("Mask sits before Pan and switches only the live picture @mobile", async ({
    frigateApp: app,
  }) => {
    await app.page.route(`**/api/${PTZ_CAMERA}/body-mask.mjpeg`, (route) =>
      route.fulfill({ contentType: "image/png", body: PLACEHOLDER_PNG }),
    );
    await open(app, "Amcrest", ["pt", "zoom"]);
    const mask = app.page.getByRole("checkbox", { name: "Mask", exact: true });
    const pan = app.page.getByRole(app.isMobile ? "button" : "group", {
      name,
      exact: true,
    });
    const player = app.page.locator("#player-container");
    const normal = player.locator(`div[data-camera="${PTZ_CAMERA}"]`);
    await expect(normal).toBeAttached();
    await expect(mask).not.toBeChecked();
    const checkboxRect = await mask.boundingBox();
    const panRect = await pan.boundingBox();
    expect(checkboxRect!.x + checkboxRect!.width).toBeLessThanOrEqual(
      panRect!.x,
    );
    await mask.focus();
    await app.page.keyboard.press("Space");
    await expect(mask).toBeChecked();
    await expect(normal).not.toBeAttached();
    await expect(
      player.getByRole("img", { name: "Live view with person bodies masked" }),
    ).toBeVisible();
    await expect(
      player.locator("video, canvas, img[src*='/latest.']"),
    ).toHaveCount(0);
    await expect(pan).toBeVisible();
    await app.page.keyboard.press("Space");
    await expect(mask).not.toBeChecked();
    await expect(normal).toBeAttached();
    await expect(
      player.locator("img[src*='body-mask.mjpeg']"),
    ).not.toBeAttached();
  });

  test("Mask on a fixed camera never falls back to raw video on error @mobile", async ({
    frigateApp: app,
  }) => {
    await app.page.route("**/api/backyard/body-mask.mjpeg", (route) =>
      route.fulfill({ contentType: "text/plain", body: "not an image" }),
    );
    await app.goto("/#backyard");
    const mask = app.page.getByRole("checkbox", { name: "Mask", exact: true });
    await mask.check();
    await expect(
      app.page.getByText(
        "Masked view unavailable. No unmasked video is shown.",
      ),
    ).toBeVisible();
    await expect(
      app.page.locator("#player-container").locator("img, video, canvas"),
    ).toHaveCount(0);
    await expect(mask).toBeChecked();
  });

  test("advertised controls send camera-specific movement followed by STOP", async ({
    frigateApp: app,
  }) => {
    await installWsFrameCapture(app.page);
    await open(app, " AMCREST Technologies ", ["pt", "zoom"]);
    if (app.isMobile)
      await app.page.getByRole("button", { name, exact: true }).click();
    const group = app.page.getByRole(app.isMobile ? "dialog" : "group", {
      name,
      exact: true,
    });
    await expect(group.getByRole("button")).toHaveCount(6);
    const expected: string[] = [];
    for (const [label, command] of [
      ["Move PTZ camera to the left", "MOVE_LEFT"],
      ["Move PTZ camera to the right", "MOVE_RIGHT"],
      ["Move PTZ camera up", "MOVE_UP"],
      ["Move PTZ camera down", "MOVE_DOWN"],
      ...(app.isMobile
        ? [
            ["Zoom PTZ camera in", "ZOOM_IN"],
            ["Zoom PTZ camera out", "ZOOM_OUT"],
          ]
        : []),
    ]) {
      await group.getByRole("button", { name: label, exact: true }).click();
      expected.push(command, "STOP");
      await expect
        .poll(async () =>
          (await readWsFrames(app.page))
            .map((f) => JSON.parse(f))
            .filter((f) => f.topic === `${PTZ_CAMERA}/ptz`)
            .map((f) => f.payload),
        )
        .toEqual(expected);
    }
  });

  test("existing desktop PTZ zoom controls share the crop without moving the camera", async ({
    frigateApp: app,
  }) => {
    test.skip(app.isMobile, "Desktop area zoom");
    await installWsFrameCapture(app.page);
    await open(app, "Amcrest", ["pt", "zoom"]);
    const plus = app.page.getByRole("button", { name: "Zoom in on an area" });
    const minus = app.page.getByRole("button", {
      name: "Zoom out to the previous view",
    });
    const toolbar = app.page.getByRole("group", { name, exact: true });
    await expect(plus).toHaveCount(2);
    await expect(minus).toHaveCount(2);
    await toolbar.getByRole("button", { name: "Zoom in on an area" }).click();
    await expect(plus.last()).toHaveAttribute("aria-pressed", "true");
    const region = app.page.getByRole("region", { name: /drag a box/i });
    const box = (await region.boundingBox())!;
    await app.page.mouse.move(
      box.x + box.width * 0.25,
      box.y + box.height * 0.25,
    );
    await app.page.mouse.down();
    await app.page.mouse.move(
      box.x + box.width * 0.6,
      box.y + box.height * 0.6,
    );
    await app.page.mouse.up();
    await expect(region).toHaveCount(0);
    await minus.last().click();
    await expect(
      toolbar.getByRole("button", { name: "Zoom out to the previous view" }),
    ).toBeDisabled();
    expect(
      (await readWsFrames(app.page))
        .map((f) => JSON.parse(f))
        .filter((f) => f.topic === `${PTZ_CAMERA}/ptz`),
    ).toEqual([]);
  });

  test("motorized zoom alone does not expose pan or tilt", async ({
    frigateApp: app,
  }) => {
    await open(app, "Amcrest", ["zoom"]);
    if (app.isMobile)
      await app.page.getByRole("button", { name, exact: true }).click();
    const group = app.page.getByRole(app.isMobile ? "dialog" : "group", {
      name,
      exact: true,
    });
    await expect(group.getByRole("button")).toHaveCount(2);
    await expect(
      group.getByRole("button", {
        name: app.isMobile ? "Zoom PTZ camera in" : "Zoom in on an area",
      }),
    ).toBeVisible();
  });

  for (const manufacturer of ["Dahua", null]) {
    test(`no new toolbar for ${manufacturer ?? "unknown manufacturer"}`, async ({
      frigateApp: app,
    }) => {
      await open(app, manufacturer, ["pt", "zoom"]);
      await expect(app.page.getByLabel(name, { exact: true })).toHaveCount(0);
    });
  }
});

test.describe("Live PTZ preset dropdown @critical", () => {
  // Migrated from ptz-overlay.spec.ts. Guards:
  //  1. After selecting a preset, the "Presets" tooltip must not re-pop.
  //  2. Keyboard shortcuts after close should not re-open the dropdown.

  test("selecting a preset closes menu cleanly and does not re-open on keyboard", async ({
    frigateApp,
  }) => {
    test.skip(frigateApp.isMobile, "PTZ preset dropdown is desktop-only");

    await frigateApp.api.install({
      config: {
        cameras: {
          [PTZ_CAMERA]: { onvif: { host: "10.0.0.50" } },
        },
      },
    });
    await frigateApp.page.route(`**/api/${PTZ_CAMERA}/ptz/info`, (route) =>
      route.fulfill({
        json: {
          name: PTZ_CAMERA,
          features: ["pt", "zoom"],
          presets: PRESET_NAMES,
          profiles: [],
        },
      }),
    );

    await installWsFrameCapture(frigateApp.page);
    await frigateApp.goto(`/#${PTZ_CAMERA}`);

    const presetTrigger = frigateApp.page.getByRole("button", {
      name: /presets/i,
    });
    await expect(presetTrigger.first()).toBeVisible({ timeout: 5_000 });
    await presetTrigger.first().click();

    const menu = frigateApp.page
      .locator('[role="menu"], [data-radix-menu-content]')
      .first();
    await expect(menu).toBeVisible({ timeout: 3_000 });

    await menu.getByRole("menuitem", { name: PRESET_NAMES[0] }).first().click();
    await expect(menu).not.toBeVisible({ timeout: 3_000 });

    await waitForWsFrame(
      frigateApp.page,
      (frame) =>
        frame.includes(`"${PTZ_CAMERA}/ptz"`) &&
        frame.includes(`preset_${PRESET_NAMES[0]}`),
    );

    await waitForBodyInteractive(frigateApp.page);
    await expectBodyInteractive(frigateApp.page);

    await expect
      .poll(
        async () =>
          frigateApp.page
            .locator('[role="tooltip"]')
            .filter({ hasText: /presets/i })
            .isVisible()
            .catch(() => false),
        { timeout: 1_000 },
      )
      .toBe(false);

    await frigateApp.page.keyboard.press("ArrowUp");
    await frigateApp.page.keyboard.press("Space");
    await frigateApp.page.keyboard.press("Enter");
    await expect
      .poll(() => menu.isVisible().catch(() => false), { timeout: 1_000 })
      .toBe(false);
  });
});

test.describe("Live mobile layout @critical @mobile", () => {
  test("mobile dashboard has no sidebar and renders cameras", async ({
    frigateApp,
  }) => {
    test.skip(!frigateApp.isMobile, "Mobile-only");
    await frigateApp.goto("/");
    await expect(frigateApp.page.locator("aside")).toHaveCount(0);
    const live = new LivePage(frigateApp.page, false);
    await expect(live.cameraCard("front_door")).toBeVisible({
      timeout: 10_000,
    });
  });

  test("mobile camera tap opens single view", async ({ frigateApp }) => {
    test.skip(!frigateApp.isMobile, "Mobile-only");
    await frigateApp.goto("/");
    const live = new LivePage(frigateApp.page, false);
    await live.cameraCard("front_door").first().click({ timeout: 10_000 });
    await expect(frigateApp.page).toHaveURL(/#front_door/);
  });

  test("mobile onvif single-camera view loads without freezing body", async ({
    frigateApp,
  }) => {
    test.skip(!frigateApp.isMobile, "Mobile-only");
    // Migrated from ptz-overlay.spec.ts — dismissable-layer dedupe smoke test.
    await frigateApp.api.install({
      config: {
        cameras: { [PTZ_CAMERA]: { onvif: { host: "10.0.0.50" } } },
      },
    });
    await frigateApp.page.route(`**/api/${PTZ_CAMERA}/ptz/info`, (route) =>
      route.fulfill({
        json: {
          name: PTZ_CAMERA,
          features: ["pt", "zoom"],
          presets: PRESET_NAMES,
          profiles: [],
        },
      }),
    );
    await frigateApp.goto(`/#${PTZ_CAMERA}`);
    await expectBodyInteractive(frigateApp.page);
    await expect(frigateApp.page.locator("body")).toBeVisible();
  });
});

test.describe("Live camera groups @medium", () => {
  test("a group with an invalid icon renders a fallback icon", async ({
    frigateApp,
  }) => {
    await frigateApp.installDefaults({
      config: {
        camera_groups: {
          outdoor: { cameras: ["front_door"], icon: "generic" },
        },
      },
    });
    await frigateApp.goto("/");
    const group = frigateApp.page
      .locator('[aria-label="Camera Groups"]:not([inert] *)')
      .first();
    await expect(group.locator("svg")).toBeVisible({ timeout: 10_000 });
  });
});

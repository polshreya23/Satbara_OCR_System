import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { after, beforeEach, test } from "node:test";
import handler from "./index.mjs";

const environmentKeys = [
  "USER_LOGIN_EMAIL",
  "USER_LOGIN_PASSWORD",
  "ADMIN_LOGIN_EMAIL",
  "ADMIN_LOGIN_PASSWORD",
  "AUTH_SECRET",
  "SATBARA_REFERENCE_CSV",
];
const originalEnvironment = Object.fromEntries(
  environmentKeys.map((key) => [key, process.env[key]]),
);

beforeEach(() => {
  for (const key of environmentKeys) delete process.env[key];
});

after(() => {
  for (const key of environmentKeys) {
    if (originalEnvironment[key] === undefined) delete process.env[key];
    else process.env[key] = originalEnvironment[key];
  }
});

async function callApi(action, { method = "GET", body, cookie, path = "/api" } = {}) {
  const headers = { host: "localhost" };
  if (body !== undefined) headers["content-type"] = "application/json";
  if (cookie) headers.cookie = cookie;

  const request = {
    method,
    url: `${path}?action=${encodeURIComponent(action)}`,
    headers,
    body: body === undefined ? undefined : JSON.stringify(body),
  };
  const response = {
    headers: {},
    setHeader(name, value) {
      this.headers[name.toLowerCase()] = value;
    },
    end(value) {
      this.body = value;
    },
  };

  await handler(request, response);
  return {
    status: response.statusCode,
    headers: response.headers,
    body: response.body ? JSON.parse(response.body) : null,
  };
}

test("local default credentials create signed sessions for both roles", async () => {
  process.env.AUTH_SECRET = "short-demo-secret";
  for (const account of [
    { role: "user", email: "user@example.com", password: "user123" },
    { role: "admin", email: "admin@example.com", password: "admin123" },
  ]) {
    const login = await callApi("login", { method: "POST", body: account });
    assert.equal(login.status, 200);
    assert.deepEqual(login.body, { email: account.email, role: account.role });
    assert.match(login.headers["set-cookie"], /HttpOnly/);

    const cookie = login.headers["set-cookie"].split(";")[0];
    const session = await callApi("session", { cookie });
    assert.equal(session.status, 200);
    assert.deepEqual(session.body, { email: account.email, role: account.role });
  }
});

test("environment credentials override demo defaults", async () => {
  process.env.USER_LOGIN_EMAIL = "custom@example.com";
  process.env.USER_LOGIN_PASSWORD = "custom-password";
  const login = await callApi("login", {
    method: "POST",
    body: {
      role: "user",
      email: "custom@example.com",
      password: "custom-password",
    },
  });
  assert.equal(login.status, 200);

  const rejected = await callApi("login", {
    method: "POST",
    body: { role: "user", email: "user@example.com", password: "user123" },
  });
  assert.equal(rejected.status, 401);
});

test("API routes enforce role checks and do not bundle private reference data", async () => {
  process.env.SATBARA_REFERENCE_CSV = `${process.cwd()}\\missing-private-data.csv`;
  const unauthenticated = await callApi("locations");
  assert.equal(unauthenticated.status, 401);

  const login = await callApi("login", {
    method: "POST",
    body: { role: "user", email: "user@example.com", password: "user123" },
  });
  assert.equal(login.status, 200);
  const lookup = await callApi("lookup", {
    method: "POST",
    body: { filename: "doc1.pdf" },
    cookie: login.headers["set-cookie"].split(";")[0],
  });
  assert.equal(lookup.status, 503);
  assert.equal(lookup.body.error, "Reference data is not configured on this server.");

  const notFound = await callApi("unknown");
  assert.equal(notFound.status, 404);

  const vercelConfig = JSON.parse(
    await readFile(new URL("../vercel.json", import.meta.url), "utf8"),
  );
  assert.equal(vercelConfig.outputDirectory, "public");
  assert.deepEqual(vercelConfig.rewrites[0], {
    source: "/api",
    destination: "/api/index",
  });
  assert.equal(vercelConfig.functions, undefined);
});

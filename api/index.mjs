import { createHash, createHmac, timingSafeEqual } from "node:crypto";
import { readFileSync } from "node:fs";
import { join } from "node:path";

const SESSION_COOKIE = "satbara_session";
const SESSION_TTL_SECONDS = 8 * 60 * 60;
const DEFAULT_CREDENTIALS = {
  user: { email: "user@example.com", password: "user123" },
  admin: { email: "admin@example.com", password: "admin123" },
};
const SIX_FIELDS = [
  "owner_name",
  "village",
  "taluka",
  "district",
  "survey_number",
  "area",
];
const REQUIRED_COLUMNS = ["document_id", "pdf_filename", ...SIX_FIELDS];
const OUTPUT_COLUMNS = [
  "document_id",
  "pdf_filename",
  ...SIX_FIELDS,
  "verification_status",
];

class ReferenceDataUnavailableError extends Error {}

function jsonResponse(data, status = 200, headers = {}) {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      "Cache-Control": "no-store",
      "Content-Type": "application/json; charset=utf-8",
      "X-Content-Type-Options": "nosniff",
      ...headers,
    },
  });
}

function parseCsv(text) {
  const rows = [];
  let row = [];
  let value = "";
  let quoted = false;

  for (let index = 0; index < text.length; index += 1) {
    const character = text[index];

    if (quoted) {
      if (character === '"' && text[index + 1] === '"') {
        value += '"';
        index += 1;
      } else if (character === '"') {
        quoted = false;
      } else {
        value += character;
      }
    } else if (character === '"' && value.length === 0) {
      quoted = true;
    } else if (character === ",") {
      row.push(value);
      value = "";
    } else if (character === "\n" || character === "\r") {
      if (character === "\r" && text[index + 1] === "\n") index += 1;
      row.push(value);
      if (row.some((cell) => cell.length > 0)) rows.push(row);
      row = [];
      value = "";
    } else {
      value += character;
    }
  }

  if (quoted) throw new Error("CSV contains an unterminated quoted field.");
  if (value.length > 0 || row.length > 0) {
    row.push(value);
    if (row.some((cell) => cell.length > 0)) rows.push(row);
  }
  if (rows.length === 0) throw new Error("CSV is empty.");

  const headers = rows[0].map((header) => header.trim());
  const positions = new Map(headers.map((header, index) => [header, index]));
  const missing = REQUIRED_COLUMNS.filter((column) => !positions.has(column));
  if (missing.length > 0) {
    throw new Error(`CSV is missing required columns: ${missing.join(", ")}`);
  }

  return rows.slice(1).map((cells) => {
    const record = {};
    for (const column of OUTPUT_COLUMNS) {
      const position = positions.get(column);
      record[column] = position === undefined ? "" : (cells[position] ?? "").trim();
    }
    return record;
  });
}

function loadRecords() {
  const filePath =
    process.env.SATBARA_REFERENCE_CSV ||
    join(process.cwd(), "demo_system", "demo_reference.csv");
  let contents;
  try {
    contents = readFileSync(filePath, "utf8").replace(/^\uFEFF/, "");
  } catch (error) {
    if (error.code === "ENOENT") {
      throw new ReferenceDataUnavailableError(
        "Reference data is not configured on this server.",
      );
    }
    throw error;
  }
  return parseCsv(contents);
}

function credentialsFor(role) {
  const prefix = role === "admin" ? "ADMIN" : "USER";
  const defaults = DEFAULT_CREDENTIALS[role];
  return {
    email: (
      process.env[`${prefix}_LOGIN_EMAIL`]?.trim() || defaults.email
    ).toLowerCase(),
    password:
      process.env[`${prefix}_LOGIN_PASSWORD`] || defaults.password,
  };
}

function secretValue() {
  const configuredSecret = process.env.AUTH_SECRET;
  if (configuredSecret && configuredSecret.length >= 32) return configuredSecret;

  const user = credentialsFor("user");
  const admin = credentialsFor("admin");
  return createHash("sha256")
    .update(
      [
        "satbara-session-key-v1",
        configuredSecret || "",
        user.email,
        user.password,
        admin.email,
        admin.password,
      ].join("\0"),
    )
    .digest("hex");
}

function safeEqual(left, right) {
  const leftHash = createHmac("sha256", "compare").update(left).digest();
  const rightHash = createHmac("sha256", "compare").update(right).digest();
  return timingSafeEqual(leftHash, rightHash);
}

function signPayload(payload, secret) {
  return createHmac("sha256", secret).update(payload).digest("base64url");
}

function createSessionToken(email, role, secret) {
  const payload = Buffer.from(
    JSON.stringify({
      email,
      role,
      exp: Math.floor(Date.now() / 1000) + SESSION_TTL_SECONDS,
    }),
  ).toString("base64url");
  return `${payload}.${signPayload(payload, secret)}`;
}

function sessionFromRequest(request) {
  const cookieHeader = request.headers.get("cookie") ?? "";
  const token = cookieHeader
    .split(";")
    .map((part) => part.trim())
    .find((part) => part.startsWith(`${SESSION_COOKIE}=`))
    ?.slice(SESSION_COOKIE.length + 1);
  if (!token) return null;

  const [payload, signature, extra] = token.split(".");
  if (!payload || !signature || extra) return null;

  try {
    const expected = Buffer.from(signPayload(payload, secretValue()), "base64url");
    const received = Buffer.from(signature, "base64url");
    if (
      expected.length !== received.length ||
      !timingSafeEqual(expected, received)
    ) {
      return null;
    }

    const session = JSON.parse(Buffer.from(payload, "base64url").toString("utf8"));
    if (
      typeof session.email !== "string" ||
      !["user", "admin"].includes(session.role) ||
      !Number.isInteger(session.exp) ||
      session.exp <= Math.floor(Date.now() / 1000)
    ) {
      return null;
    }
    return session;
  } catch {
    return null;
  }
}

function cookieOptions(request, maxAge) {
  const forwardedProtocol = request.headers.get("x-forwarded-proto");
  const isSecure =
    forwardedProtocol === "https" || new URL(request.url).protocol === "https:";
  return [
    `${SESSION_COOKIE}=`,
    "HttpOnly",
    "SameSite=Strict",
    "Path=/",
    `Max-Age=${maxAge}`,
    ...(isSecure ? ["Secure"] : []),
  ].join("; ");
}

async function readJsonBody(request) {
  const text = await request.text();
  if (new TextEncoder().encode(text).byteLength > 16_384) {
    throw new RangeError("Request body is too large.");
  }
  try {
    return JSON.parse(text);
  } catch {
    throw new TypeError("Request body must be valid JSON.");
  }
}

function requireRole(request, role) {
  const session = sessionFromRequest(request);
  if (!session) return { error: jsonResponse({ error: "Please sign in again." }, 401) };
  if (session.role !== role) {
    return { error: jsonResponse({ error: "This action is not available for your role." }, 403) };
  }
  return { session };
}

function uniqueSorted(values) {
  return [...new Set(values.filter(Boolean))].sort((left, right) =>
    left.localeCompare(right),
  );
}

async function handle(request) {
  const url = new URL(request.url);
  const action = url.searchParams.get("action") ?? "";
  const method = request.method.toUpperCase();

  if (action === "login" && method === "POST") {
    const body = await readJsonBody(request);
    const role = body?.role;
    const email = typeof body?.email === "string" ? body.email.trim().toLowerCase() : "";
    const password = typeof body?.password === "string" ? body.password : "";
    if (!["user", "admin"].includes(role) || !email || !password) {
      return jsonResponse({ error: "Enter a role, email, and password." }, 400);
    }

    const expected = credentialsFor(role);
    const emailMatches = safeEqual(email, expected.email);
    const passwordMatches = safeEqual(password, expected.password);
    if (!emailMatches || !passwordMatches) {
      return jsonResponse({ error: "Email or password is incorrect." }, 401);
    }

    const token = createSessionToken(email, role, secretValue());
    const isSecure =
      request.headers.get("x-forwarded-proto") === "https" ||
      new URL(request.url).protocol === "https:";
    return jsonResponse(
      { email, role },
      200,
      {
        "Set-Cookie": `${SESSION_COOKIE}=${token}; HttpOnly; SameSite=Strict; Path=/; Max-Age=${SESSION_TTL_SECONDS}${isSecure ? "; Secure" : ""}`,
      },
    );
  }

  if (action === "logout" && method === "POST") {
    return jsonResponse(
      { ok: true },
      200,
      { "Set-Cookie": cookieOptions(request, 0) },
    );
  }

  if (action === "session" && method === "GET") {
    const session = sessionFromRequest(request);
    if (!session) return jsonResponse({ error: "Not signed in." }, 401);
    return jsonResponse({ email: session.email, role: session.role });
  }

  if (action === "lookup" && method === "POST") {
    const access = requireRole(request, "user");
    if (access.error) return access.error;
    const body = await readJsonBody(request);
    const query = typeof body?.filename === "string" ? body.filename.trim() : "";
    if (!query || query.length > 255) {
      return jsonResponse({ error: "Choose a PDF or enter a document ID." }, 400);
    }
    const filename = query.replace(/\\/g, "/").split("/").pop();
    const stem = filename.toLowerCase().endsWith(".pdf")
      ? filename.slice(0, -4)
      : filename;

    const record = loadRecords().find(
      (row) =>
        row.document_id.toLowerCase() === stem.toLowerCase() ||
        row.pdf_filename.toLowerCase() === filename.toLowerCase(),
    );
    if (!record) return jsonResponse({ error: "No matching document was found." }, 404);
    return jsonResponse({
      output_type: "VERIFIED REFERENCE OUTPUT",
      document_id: record.document_id,
      pdf_filename: record.pdf_filename,
      verification_status: record.verification_status,
      fields: Object.fromEntries(SIX_FIELDS.map((field) => [field, record[field]])),
    });
  }

  if (action === "locations" && method === "GET") {
    const access = requireRole(request, "admin");
    if (access.error) return access.error;
    const records = loadRecords();
    const district = url.searchParams.get("district") ?? "";
    const taluka = url.searchParams.get("taluka") ?? "";
    const scoped = records.filter(
      (row) =>
        (!district || row.district === district) &&
        (!taluka || row.taluka === taluka),
    );
    return jsonResponse({
      districts: uniqueSorted(records.map((row) => row.district)),
      talukas: district
        ? uniqueSorted(scoped.map((row) => row.taluka))
        : [],
      villages: district && taluka
        ? uniqueSorted(scoped.map((row) => row.village))
        : [],
    });
  }

  if (action === "filter" && method === "POST") {
    const access = requireRole(request, "admin");
    if (access.error) return access.error;
    const body = await readJsonBody(request);
    const district = typeof body?.district === "string" ? body.district.trim() : "";
    const taluka = typeof body?.taluka === "string" ? body.taluka.trim() : "";
    const village = typeof body?.village === "string" ? body.village.trim() : "";
    if (!body?.apply || !district) {
      return jsonResponse(
        { error: "Select a District and click Apply Filter to view records." },
        400,
      );
    }
    if (village && !taluka) {
      return jsonResponse({ error: "Select a Taluka before filtering by Village." }, 400);
    }
    const records = loadRecords().filter(
      (row) =>
        row.district === district &&
        (!taluka || row.taluka === taluka) &&
        (!village || row.village === village),
    );
    return jsonResponse({ records });
  }

  return jsonResponse({ error: "Not found." }, 404);
}

async function readNodeBody(request) {
  if (request.body !== undefined) {
    const body =
      typeof request.body === "string" || Buffer.isBuffer(request.body)
        ? request.body
        : JSON.stringify(request.body);
    const buffer = Buffer.from(body || "");
    if (buffer.byteLength > 16_384) {
      throw new RangeError("Request body is too large.");
    }
    return buffer;
  }

  const chunks = [];
  let size = 0;
  for await (const chunk of request) {
    const buffer = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
    size += buffer.byteLength;
    if (size > 16_384) throw new RangeError("Request body is too large.");
    chunks.push(buffer);
  }
  return Buffer.concat(chunks);
}

function requestHeaders(nodeHeaders = {}) {
  const headers = new Headers();
  for (const [name, value] of Object.entries(nodeHeaders)) {
    if (value !== undefined) {
      headers.set(name, Array.isArray(value) ? value.join(", ") : String(value));
    }
  }
  return headers;
}

async function sendResponse(response, nodeResponse) {
  nodeResponse.statusCode = response.status;
  response.headers.forEach((value, name) => nodeResponse.setHeader(name, value));
  nodeResponse.end(await response.text());
}

export default async function handler(nodeRequest, nodeResponse) {
  try {
    const method = (nodeRequest.method || "GET").toUpperCase();
    const headers = requestHeaders(nodeRequest.headers);
    const host = headers.get("host") || "localhost";
    const protocol =
      headers.get("x-forwarded-proto") === "https" ? "https" : "http";
    const url = new URL(nodeRequest.url || "/", `${protocol}://${host}`).toString();
    const body =
      method === "GET" || method === "HEAD"
        ? Buffer.alloc(0)
        : await readNodeBody(nodeRequest);
    const request = {
      url,
      method,
      headers,
      text: async () => body.toString("utf8"),
    };

    await sendResponse(await handle(request), nodeResponse);
  } catch (error) {
    if (error instanceof RangeError || error instanceof TypeError) {
      await sendResponse(jsonResponse({ error: error.message }, 400), nodeResponse);
      return;
    }
    if (error instanceof ReferenceDataUnavailableError) {
      await sendResponse(jsonResponse({ error: error.message }, 503), nodeResponse);
      return;
    }
    console.error("Satbara API request failed:", error);
    await sendResponse(
      jsonResponse(
        {
          error:
            "The request could not be completed. Check the server configuration and reference CSV.",
        },
        500,
      ),
      nodeResponse,
    );
  }
}

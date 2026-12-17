import { test } from "node:test";
import assert from "node:assert/strict";
import { Redactor } from "../dist/index.js";
import { PIIRedactingSpanProcessor } from "../dist/otel/spanProcessor.js";
import {
  BasicTracerProvider,
  InMemorySpanExporter,
  SimpleSpanProcessor,
} from "@opentelemetry/sdk-trace-base";

const redactor = new Redactor();

test("redacts text with whitespace-trimmed spans", async () => {
  const { redactedText, spans } = await redactor.redact("Email john@example.com or call 555-0100.");
  assert.equal(redactedText, "Email [EMAIL_1] or call [PHONE_1].");
  assert.deepEqual(spans, [[6, 22, "EMAIL"], [31, 39, "PHONE"]]);
});

test("same value gets the same number across a JSON structure", async () => {
  const out = await redactor.redactValue({
    content: "Book for Sarah Connor.",
    arguments: JSON.stringify({ name: "Sarah Connor" }),
  });
  assert.equal(out.content, "Book for [NAME_1].");
  assert.equal(JSON.parse(out.arguments).name, "[NAME_1]");
});

test("timestamps are not redacted by default", async () => {
  const { redactedText } = await redactor.redact("[09:42:17] worker started");
  assert.equal(redactedText, "[09:42:17] worker started");
});

test("OTel: no raw PII reaches the exporter, even with SimpleSpanProcessor", async () => {
  const exporter = new InMemorySpanExporter();
  const processor = await PIIRedactingSpanProcessor.create({ redactor, next: new SimpleSpanProcessor(exporter) });
  const provider = new BasicTracerProvider();
  provider.addSpanProcessor(processor);
  const span = provider.getTracer("t").startSpan("llm");
  span.setAttribute("gen_ai.prompt", "Email john@example.com or call 555-0100.");
  span.setAttribute("gen_ai.usage.input_tokens", 12);
  span.addEvent("message", { content: "I am Sarah Connor" });
  span.setStatus({ code: 2, message: "lookup failed for john@example.com" });
  span.end();
  await processor.forceFlush();
  const [out] = exporter.getFinishedSpans();
  assert.equal(out.attributes["gen_ai.prompt"], "Email [EMAIL_1] or call [PHONE_1].");
  assert.equal(out.attributes["gen_ai.usage.input_tokens"], 12);
  assert.ok(!JSON.stringify(out.events).includes("Sarah Connor"));
  assert.equal(out.status.message, "lookup failed for [EMAIL_1]");
});

import { fieldRule, KEEP } from "../dist/index.js";

test("field rule table matches the Python package", () => {
  const cases = [
    ["gen_ai.tool.call.id", "call_8f2k1x", KEEP], ["toolCallId", "toolu_01ABC", KEEP],
    ["response_id", "resp_123", KEEP], ["id", "msg_abc", KEEP], ["itemId", "8538875209", KEEP],
    ["langfuse.trace_id", "abc123", KEEP], ["tokens.input", "1532", KEEP],
    ["ai.response.msToFirstChunk", "843.2", KEEP], ["model_id", "gpt-4o", KEEP],
    ["agnost.user_id", "a7f3e2", "ID_NUMBER"], ["email", "jane@acme.com", "EMAIL"],
    ["customer_email", "x@y.z", "EMAIL"], ["phone_number", "+1 415 555 0100", "PHONE"],
    ["first_name", "Jane", "NAME"], ["customerName", "Jane Doe", "NAME"],
    ["ip_address", "10.0.0.1", "ONLINE_ID"], ["username", "jdoe", "ONLINE_ID"],
    ["session_id", "abc", null], ["code", "4821", null], ["input", "4155550199", null],
    ["name", "Jane Doe", null], ["address", "1 Main St", null], ["api_key", "sk-xxx", null],
    ["password", "hunter2", null], ["user_id", "anonymous", null],
    ["trace_id", "has spaces in it", null], ["content", "hello", null],
  ];
  for (const [f, v, exp] of cases) assert.equal(fieldRule(f, v), exp, f);
});

test("hard evidence beats the field name; parent key makes a bare id personal", () => {
  assert.equal(fieldRule("transaction_id", "4111111111111111"), null);
  assert.equal(fieldRule("id", "jane@acme.com"), null);
  assert.equal(fieldRule("id", "u_42", "user"), "ID_NUMBER");
  assert.equal(fieldRule("id", "msg_1", "message"), KEEP);
});

test("redactValue uses field names", async () => {
  const msg = {
    id: "msg_01HX9", user: { id: "u_8812" }, user_email: "jane@acme.com",
    tool_calls: [{ id: "call_8f2k1x", function: { name: "lookup", arguments: JSON.stringify({ customer_name: "Jane Doe", order_id: "W3916020" }) } }],
    usage: { tokens: { input: "1532" } },
  };
  const out = await redactor.redactValue(msg);
  assert.equal(out.id, "msg_01HX9");
  assert.equal(out.tool_calls[0].id, "call_8f2k1x");
  assert.equal(out.usage.tokens.input, "1532");
  assert.ok(!JSON.stringify(out).includes("u_8812"));
  assert.ok(!JSON.stringify(out).includes("jane@acme.com"));
  const args = JSON.parse(out.tool_calls[0].function.arguments);
  assert.equal(args.order_id, "W3916020");
  assert.ok(!args.customer_name.includes("Jane Doe"));
});

test("cookie values in name/value entries are redacted, ordinary pairs are not", async () => {
  const auth = "6f1ed002ab5595859014ebf0951522d9e6b3ff8a";
  const sid = "9b74c9897bac770ffc029102a200c5de2f1a0c7e";
  const setCookies = {
    tool: "browser.set_cookies",
    args: { cookies: [
      { name: "auth_token", value: auth, domain: ".x.com" },
      { name: "ct0", value: sid, url: "https://x.com" },
    ] },
  };
  const { redactedText } = await redactor.redact(JSON.stringify(setCookies));
  assert.ok(!redactedText.includes(auth) && !redactedText.includes(sid));
  const out = await redactor.redactValue(setCookies);
  assert.deepEqual(out.args.cookies.map((c) => c.value), ["[SECRET_1]", "[SECRET_2]"]);
  assert.equal((await redactor.redactValue({ name: "session", value: sid })).value, "[SECRET_1]");

  const benign = [
    { name: "theme", value: "dark" },
    { name: "session", value: "morning" },
    { name: "auth_method", value: "oauth2_client_credentials" },
  ];
  assert.deepEqual(await redactor.redactValue(benign), benign);
  assert.equal((await redactor.redact(JSON.stringify(benign))).redactedText, JSON.stringify(benign));
});

test("OTel processor uses attribute names", async () => {
  const exporter = new InMemorySpanExporter();
  const processor = await PIIRedactingSpanProcessor.create({ redactor, next: new SimpleSpanProcessor(exporter) });
  const provider = new BasicTracerProvider();
  provider.addSpanProcessor(processor);
  const span = provider.getTracer("t").startSpan("tool");
  span.setAttribute("gen_ai.tool.call.id", "call_8f2k1x");
  span.setAttribute("ai.response.msToFinish", "1843");
  span.setAttribute("agnost.user_id", "a7f3e2c1");
  span.setAttribute("agnost.input", JSON.stringify({ id: "toolu_01ABC", email: "jane@acme.com" }));
  span.end();
  await processor.forceFlush();
  const [out] = exporter.getFinishedSpans();
  assert.equal(out.attributes["gen_ai.tool.call.id"], "call_8f2k1x");
  assert.equal(out.attributes["ai.response.msToFinish"], "1843");
  assert.ok(!out.attributes["agnost.user_id"].includes("a7f3e2c1"));
  const inner = JSON.parse(out.attributes["agnost.input"]);
  assert.equal(inner.id, "toolu_01ABC");
  assert.ok(!inner.email.includes("jane@acme.com"));
});

test("repeated sentences stay redacted", async () => {
  const text = Array(100).fill("Customer Jane Doe (jane.doe@acme.com) asked about order W3916020.").join(" ");
  const { redactedText } = await redactor.redact(text);
  assert.ok(!redactedText.includes("Jane Doe"));
  assert.ok(!redactedText.includes("jane.doe@acme.com"));
});

test("field rules: real-trace id fields kept, person ids redacted", async () => {
  const { fieldRule, KEEP } = await import("../dist/index.js");
  for (const [f, v] of [["trackId", "Zg92pJkCsDua3xqyFFJ7y"], ["items.id", "x7Zqz"], ["session.id", "dc9fd5d4-d658-46ce-a8ae-4b50b78e4b82"], ["ai.response.msToFirstChunk", "1733.8531280001625"]]) {
    assert.equal(fieldRule(f, v), KEEP, f);
  }
  for (const [f, v] of [["lead_id", "L123"], ["contactId", "c1"], ["langfuse.trace.metadata.identity", "JA4KoD"]]) {
    assert.equal(fieldRule(f, v), "ID_NUMBER", f);
  }
  assert.equal(fieldRule("session_id", "abcdef123"), null);
});

test("numeric JSON values: phones and cards redacted, timestamps and counts kept", async () => {
  const out = await redactor.redactValue({ phone: 4155550100, card_number: 4111111111111111, timestamp: 1765843200000000, count: 42, order_id: 4111111111111111 });
  assert.equal(out.phone, "[PHONE_1]");
  assert.notEqual(out.card_number, 4111111111111111);
  assert.notEqual(out.order_id, 4111111111111111);
  assert.equal(out.timestamp, 1765843200000000);
  assert.equal(out.count, 42);
});

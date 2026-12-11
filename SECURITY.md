# Security

Please do not report security vulnerabilities in public issues.

Report them privately through GitHub: open the **Security** tab of this repository and choose **Report a vulnerability**. We will acknowledge your report and keep you updated while we investigate and fix it. If you can't use GitHub's form, email security@appcues.com.

## What this SDK sends

The SDK runs on your server and sends data to Appcues (`https://otlp.appcues.net` by default, `https://otlp.eu.appcues.net` when you pass it as `endpoint`) over HTTPS:

- The user and group ids and properties you pass in.
- For each chat turn: the user's message, the reply, model and tool call details, token counts, and your `metadata`.
- With tracing (`span_processor()` or `start_tracing()`): by default only spans with an OpenTelemetry GenAI attribute (a key starting `gen_ai.`), `user.id` or `session.id` leave your app, with their attributes. That covers your turns, the SDK's model, tool and MCP spans, and your framework's AI spans; web requests, database queries and other spans stay out, unless your instrumentation puts one of those attributes on them. Pass `should_export_span` to `span_processor()` or `start_tracing()` to narrow that (for example to your turns only) or widen it (up to every span in the tracing setup). See [What is sent](README.md#what-is-sent) in the README.

Never put secrets or personal data in `metadata`.

Every request carries the app key, which is for servers only: it names your account and the app. The key is never in a failure the SDK builds: a write's 4xx message is passed on as Appcues returned it, with the key removed (Appcues doesn't echo it), and an error from a request, one raised by an `http` transport you pass to `init` included, is passed on with the key removed.

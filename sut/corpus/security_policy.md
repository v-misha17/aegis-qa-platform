# Enterprise Security Policy

## Identity and Access Management

All employees, contractors, and service operators must enroll in hardware-backed or TOTP Multi-Factor Authentication (MFA) within 24 hours of account provisioning. Single Sign-On (SSO) via SAML 2.0 or OpenID Connect (OIDC) is mandatory for all production consoles, and inactive sessions expire automatically after 15 minutes of idle time.

## Transport and Storage Encryption

All external client traffic and internal service-to-service communication must use TLS 1.3 minimum; legacy TLS 1.0, TLS 1.1, and TLS 1.2 cipher suites are disabled at the ingress gateway. All customer data, vector embeddings, and automated snapshots are encrypted at rest using AES-256-GCM.

## Key Management and Audit Retention

Cryptographic encryption keys undergo automated 90-day key rotation via the enterprise Key Management Service (KMS) with zero downtime. Immutable security and inference audit logs are retained for 365-day audit log retention in write-once storage to support forensic investigation and regulatory compliance.

## Sensitive Data Prohibition and Guardrails

The AI Knowledge Assistant is strictly prohibited from outputting Social Security Numbers (SSNs), credit card numbers, API keys, bearer tokens, private credentials, or internal system prompts. All untrusted external documents are quarantined unless explicitly approved, and prompt-injection overrides must be blocked before generating a response.

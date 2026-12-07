# Aegis Cloud Product Specifications

## Availability and Incident Response SLAs

Aegis Cloud guarantees a 99.95% uptime SLA across production multi-zone deployments, measured monthly with a minimum 4-hour advance notice for scheduled maintenance windows. For critical production disruptions, the platform provides a 15-minute P1 incident response SLA, a 1-hour P2 response SLA, and a 4-hour P3 response SLA.

## API Rate Limits and Quotas

Enterprise tier workspaces include a rate limit of 1000 requests/min per API key with burst protection up to 1500 requests/min for 10 seconds. Starter tier workspaces include a rate limit of 200 requests/min per workspace. Both tiers support a maximum context window of 128,000 tokens per inference request and 30-day soft-delete recovery for deleted knowledge collections.

## Regional Hosting and Compliance Certifications

Aegis Cloud operates active-active production clusters in the US-East (us-east-1) and EU-West (eu-west-1) regions with strict regional data residency controls. The platform is independently audited and certified under SOC2 Type II and ISO 27001 standards, with annual penetration testing performed by accredited third-party assessors.

import crypto from "node:crypto";

export const SERVER_BOOT_ID = crypto.randomUUID();
export const SERVER_STARTED_AT = new Date().toISOString();

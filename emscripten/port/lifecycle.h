#pragma once
#ifdef __cplusplus
extern "C" {
#endif
// For LIFECYCLE EXPLICIT only. From the serialized owner, after releasing
// handles and stopping producers. May suspend. Keep read destinations valid.
// Returns 1 after clean retirement, 0 on failure or while already retiring.
// The first status is reported to Module.onOpenCLComplete exactly once.
int clwgpuShutdown(int status);
#ifdef __cplusplus
}
#endif

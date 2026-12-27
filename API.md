# OpenCL 1.2 host entry points in 0.4.0-alpha.6

The 88 declarations comprise 33 supported, 29 restricted, four experimental, one rejected and 21 missing. Supported describes only the previously qualified [documented subset](README.md). Restricted means partially implemented. Experimental calls and any interaction with experimental behavior require separate qualification. Rejected means an explicit refusal. Unimplemented means a missing definition. A linked symbol alone provides no evidence of correctness.

[Read the mandatory owner, dependency and map rules](README.md#event-and-map-limits). Every newly introduced host-gated or mapped path is experimental, including when reached through an otherwise supported entry point.

| Classification | C symbols | Behavior |
|---|---|---|
| Restricted | clGetPlatformIDs clGetPlatformInfo clGetDeviceIDs clGetDeviceInfo | One platform, one available WebGPU device. GPU/default enumeration, selected identifiers and limit queries. Root parent, reference count, unavailable partitioning, empty built-in kernel and extension lists. No CPU adapter fallback, image support, compiler or linker availability. |
| Supported | clRetainDevice clReleaseDevice | Validate the singleton root device. |
| Restricted | clCreateContext clCreateContextFromType | Single selected device, platform property or no properties. No notification callback. |
| Supported | clGetContextInfo | All four context queries. Explicit property list snapshot, null inputs, reference count, actual device and count. |
| Supported | clRetainContext clReleaseContext clRetainCommandQueue clReleaseCommandQueue | Reference counting with parent ownership. |
| Restricted | clCreateCommandQueue | Property mask zero. In order, one physical FIFO. No profiling or out-of-order mode. |
| Supported | clGetCommandQueueInfo | All four queue queries. Borrowed context and device, properties and application reference count. |
| Supported | clGetMemObjectInfo | Root and view queries. Exact create flags, byte size, parent, map, pointer and lifetime evidence. |
| Restricted | clGetKernelInfo | Five common keys plus source attributes when available. No fabricated source attribute for packages without evidence. |
| Restricted | clCreateBuffer | Nonzero four-byte multiple within device limits. Host and kernel flags are independent. COPY_HOST_PTR allowed, USE_HOST_PTR refused. Mapping has separate experimental limits. |
| Supported | clRetainMemObject clReleaseMemObject | Buffer handles within this context. |
| Restricted | clCreateProgramWithSource clBuildProgram | Exact concatenated bytes and exact options in an installed registry. No build callback or live-kernel rebuild. Missing source and unsupported options fail with build diagnostics. |
| Restricted | clGetProgramInfo clGetProgramBuildInfo | Context, device list/count, source, application references, executable kernel names and size_t count. Build status, options and log. No binary export. |
| Supported | clCreateKernelsInProgram | Bounded enumeration of each successfully built program's public entries. Distinct objects, count only, undersized outputs, failure rollback and rebuild exclusion. |
| Supported | clRetainProgram clReleaseProgram clRetainKernel clReleaseKernel | Child ownership and command lifetimes. |
| Restricted | clCreateKernel clSetKernelArg clGetKernelWorkGroupInfo | Registered entry name, complete ordinals, exact POD or buffer-handle size. No caller-sized local arguments. Workgroup size, compile size and static local memory queries only. |
| Restricted | clEnqueueReadBuffer clEnqueueWriteBuffer | Blocking or nonblocking linear transfers, nonempty and 4-byte aligned, checked bounds. Keep host memory valid until completion. Forbidden host direction returns CL_INVALID_OPERATION before enqueue. Nonblocking host reads and writes overlapping an SDK map lease return CL_INVALID_OPERATION. |
| Restricted | clEnqueueNDRangeKernel | Exact admitted rank, divisible nonzero global range, zero offset. Snapshot arguments and hold storage until retirement. |
| Supported | clFlush clFinish | One physical FIFO. Flush drives available submissions without waiting. Finish waits for outstanding work. An unresolved host dependency may require an explicit signal before finish. |
| Supported | clGetEventInfo | Queue, context, type, reference count and status. An experimental user event reports no command queue and type CL_COMMAND_USER. |
| Supported | clWaitForEvents | Snapshot event list and validate context before suspension. A wait requiring an unresolved host signal returns CL_INVALID_OPERATION. Failed dependencies report CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST. |
| Supported | clRetainEvent clReleaseEvent | Accepted command events. The experimental host-event path refuses to orphan dependent work by releasing the last outstanding signaller. |
| Experimental | clEnqueueMapBuffer clEnqueueUnmapMemObject | Host staging. Nonempty four-byte-aligned window on a root buffer or aligned direct view. Overlapping reads only. Wait before access. Unmap on the exact view. No shared GPU pointer. |
| Rejected | clGetEventProfilingInfo | CL_PROFILING_INFO_NOT_AVAILABLE for valid events. Wall time is not a GPU timestamp. |
| Unimplemented | clCreateSubDevices | No device partitioning. |
| Restricted | clSetMemObjectDestructorCallback | One-shot reverse-order notifications for buffers and views after pending commands retire. Finite synchronous callbacks only. No reentry or USE_HOST_PTR. |
| Restricted | clCreateSubBuffer | Parent-backed regions. One level, 256-byte origin, positive 4-byte multiple. Same-root kernel aliases refused. Views independently inherit or narrow host and kernel permissions. |
| Supported | clGetSupportedImageFormats | Image-format discovery validates the request and returns zero formats for all six OpenCL 1.2 image types. No image objects. |
| Unimplemented | clCreateImage clCreateImage2D clCreateImage3D clGetImageInfo clCreateSampler clRetainSampler clReleaseSampler clGetSamplerInfo | No OpenCL image/sampler objects. |
| Unimplemented | clCreateProgramWithBinary clCreateProgramWithBuiltInKernels clCompileProgram clLinkProgram | No binary import, split compiler or program linker. |
| Supported | clUnloadCompiler clUnloadPlatformCompiler | Advisory unload with platform validation. No online compiler or AOT registry eviction. |
| Supported | clGetKernelArgInfo | All five selectors on plain buffers-v1 with exact -cl-kernel-arg-info. No argument table for empty options, legacy or experimental paths. Missing metadata returns CL_KERNEL_ARG_INFO_NOT_AVAILABLE. |
| Restricted | clSetEventCallback | Submitted, running and complete notifications on the single owner. No reentrant mutation. Delivery requires owner progress. Host-event behavior is experimental. |
| Experimental | clCreateUserEvent clSetUserEventStatus | Single owner, same context. Starts submitted, then CL_COMPLETE or a negative terminal status once. Limited deferred commands. After signaling, the serialized owner drives pending work in queue order. Check the final command status separately. No independent thread or unconditional progress guarantee. |
| Restricted | clEnqueueCopyBuffer clEnqueueFillBuffer | Root and view byte transfers including subword offsets, disjoint self-copy and 1–128 byte power-of-two patterns. Nonempty, same-context. Root-relative overlap checks include admitted sub-buffers. |
| Restricted | clEnqueueCopyBufferRect clEnqueueReadBufferRect clEnqueueWriteBufferRect | Pitched buffers and views, four-byte device granularity, at most 4,096 rows. Includes host padding preservation, checked addresses, host access checks and disjoint same-root copies. Nonblocking host transfers overlapping an SDK map lease return CL_INVALID_OPERATION. |
| Restricted | clEnqueueMigrateMemObjects | Resident buffers and sub-buffers, destination is the same single device. Flags zero only. No host migration or discard. |
| Unimplemented | clEnqueueReadImage clEnqueueWriteImage clEnqueueMapImage clEnqueueFillImage clEnqueueCopyImage clEnqueueCopyBufferToImage clEnqueueCopyImageToBuffer | No image transfers. |
| Restricted | clEnqueueTask | One work-item, 1D only, local size one must be in the exact compiled package. Shares the validated launch path, with distinct task event type. |
| Supported | clEnqueueMarkerWithWaitList clEnqueueBarrierWithWaitList | In-order queues sharing a FIFO. Empty or explicit lists and optional output events. Host-gated paths are experimental. No device timestamps. |
| Supported | clEnqueueMarker clEnqueueBarrier clEnqueueWaitForEvents | Original in-order queue commands. Marker requires an event output. Wait requires a nonempty list. Host-gated paths are experimental. |
| Unimplemented | clEnqueueNativeKernel | No host kernel. |
| Supported | clGetExtensionFunctionAddress clGetExtensionFunctionAddressForPlatform | Empty extension catalog. Neither lookup exposes core symbols, browser imports or application kernels. No extension addresses available. |

// Prints the Mac's power sensors as CSV, about ten times a second, until stopped.
//
// Sensors come from the SMC (watts, refreshed about once a second), the GPU's energy from IOReport
// (nanojoules, cumulative). Both are only read. The names of the SMC keys are not documented; see
// the calibration in docs/research for what each one follows.
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <dlfcn.h>
#include <mach/mach.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

enum { READ_VALUE = 5, READ_INDEX = 8, READ_INFO = 9, MAX_SENSORS = 256, INTERVAL_US = 100000 };

typedef struct {  // the layout that the AppleSMC driver expects
  uint32_t key;
  struct { uint8_t major, minor, build, reserved; uint16_t release; } version;
  struct { uint16_t version, length; uint32_t cpu, gpu, memory; } limits;
  struct { uint32_t size, type; uint8_t attributes; } info;
  uint8_t result, status, command;
  uint32_t index;
  uint8_t bytes[32];
} smc_packet;
_Static_assert(sizeof(smc_packet) == 80, "the driver rejects any other size");

static io_connect_t smc;
static volatile sig_atomic_t stop_requested;

static void on_signal(int signal_number) {
  (void)signal_number;
  stop_requested = 1;
}

static uint32_t code(const char *name) {
  return (uint32_t)name[0] << 24 | (uint32_t)name[1] << 16 | (uint32_t)name[2] << 8 |
         (uint32_t)name[3];
}

static int call(const smc_packet *in, smc_packet *out) {
  size_t size = sizeof *out;
  const kern_return_t status = IOConnectCallStructMethod(smc, 2, in, sizeof *in, out, &size);
  return status == KERN_SUCCESS && out->result == 0 ? 0 : -1;
}

// Prepares the request for a sensor's value. Fails for anything that is not a float.
static int prepare(uint32_t key, smc_packet *request) {
  smc_packet info;
  *request = (smc_packet){.key = key, .command = READ_INFO};
  if (call(request, &info) != 0) return -1;
  request->info.size = info.info.size;
  request->command = READ_VALUE;
  return info.info.type == code("flt ") ? 0 : 1;
}

static int find_sensors(smc_packet *sensors) {
  smc_packet request, answer;
  if (prepare(code("#KEY"), &request) < 0 || call(&request, &answer) != 0) return -1;
  uint32_t keys;
  memcpy(&keys, answer.bytes, sizeof keys);
  keys = CFSwapInt32BigToHost(keys);
  int found = 0;
  for (uint32_t i = 0; i < keys && found < MAX_SENSORS; i++) {
    const smc_packet by_index = {.command = READ_INDEX, .index = i};
    if (call(&by_index, &answer) != 0 || answer.key >> 24 != 'P') continue;
    if (prepare(answer.key, &sensors[found]) == 0) found++;
  }
  return found;
}

typedef struct {
  const void *subscription;
  CFMutableDictionaryRef channels;
  CFDictionaryRef (*sample)(const void *, CFMutableDictionaryRef, CFTypeRef);
  int64_t (*value)(CFDictionaryRef, int);
} gpu_meter;

static int open_gpu_meter(gpu_meter *meter) {
  void *library = dlopen("/usr/lib/libIOReport.dylib", RTLD_NOW);
  if (library == NULL) return -1;
  CFDictionaryRef (*copy)(CFStringRef, CFStringRef, uint64_t, uint64_t, uint64_t);
  const void *(*subscribe)(void *, CFMutableDictionaryRef, CFMutableDictionaryRef *, uint64_t,
                           CFTypeRef);
  CFStringRef (*name)(CFDictionaryRef);
  const struct { const char *name; void **slot; } symbols[] = {
      {"IOReportCopyChannelsInGroup", (void **)&copy},
      {"IOReportCreateSubscription", (void **)&subscribe},
      {"IOReportChannelGetChannelName", (void **)&name},
      {"IOReportCreateSamples", (void **)&meter->sample},
      {"IOReportSimpleGetIntegerValue", (void **)&meter->value},
  };
  for (size_t i = 0; i < sizeof symbols / sizeof *symbols; i++) {
    *symbols[i].slot = dlsym(library, symbols[i].name);
    if (*symbols[i].slot == NULL) return -1;
  }
  CFDictionaryRef group = copy(CFSTR("Energy Model"), NULL, 0, 0, 0);
  CFArrayRef all = group ? CFDictionaryGetValue(group, CFSTR("IOReportChannels")) : NULL;
  if (all == NULL) return -1;
  CFMutableArrayRef wanted = CFArrayCreateMutable(NULL, 0, &kCFTypeArrayCallBacks);
  for (CFIndex i = 0; i < CFArrayGetCount(all); i++) {
    CFDictionaryRef channel = CFArrayGetValueAtIndex(all, i);
    if (CFEqual(name(channel), CFSTR("GPU Energy"))) CFArrayAppendValue(wanted, channel);
  }
  if (CFArrayGetCount(wanted) != 1) return -1;
  CFMutableDictionaryRef request = CFDictionaryCreateMutableCopy(NULL, 0, group);
  CFDictionarySetValue(request, CFSTR("IOReportChannels"), wanted);
  meter->subscription = subscribe(NULL, request, &meter->channels, 0, NULL);
  return meter->subscription ? 0 : -1;
}

static int64_t gpu_energy(const gpu_meter *meter) {
  CFDictionaryRef sample = meter->sample(meter->subscription, meter->channels, NULL);
  CFArrayRef channels = CFDictionaryGetValue(sample, CFSTR("IOReportChannels"));
  const int64_t energy = meter->value(CFArrayGetValueAtIndex(channels, 0), 0);
  CFRelease(sample);
  return energy;
}

int main(void) {
  signal(SIGINT, on_signal);
  signal(SIGTERM, on_signal);
  const io_service_t service =
      IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AppleSMC"));
  static smc_packet sensors[MAX_SENSORS];
  gpu_meter meter;
  int count = -1;
  if (service != 0 && IOServiceOpen(service, mach_task_self(), 0, &smc) == KERN_SUCCESS) {
    count = find_sensors(sensors);
  }
  if (count <= 0 || open_gpu_meter(&meter) != 0) {
    fprintf(stderr, "power: no power sensors on this machine\n");
    return 1;
  }
  printf("t_ns,gpu_nj");
  for (int i = 0; i < count; i++) {
    const uint32_t key = sensors[i].key;
    printf(",%c%c%c%c", (int)(key >> 24), (int)(key >> 16 & 255), (int)(key >> 8 & 255),
           (int)(key & 255));
  }
  printf("\n");
  while (!stop_requested) {
    printf("%llu,%lld", clock_gettime_nsec_np(CLOCK_UPTIME_RAW), gpu_energy(&meter));
    for (int i = 0; i < count; i++) {
      smc_packet answer;
      float watts = 0;
      if (call(&sensors[i], &answer) == 0) memcpy(&watts, answer.bytes, sizeof watts);
      printf(",%.4f", watts);
    }
    printf("\n");
    fflush(stdout);
    usleep(INTERVAL_US);
  }
  return 0;
}

#include "dcs.h"

#include <CoreFoundation/CoreFoundation.h>
#include <dlfcn.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef const void *subscription_ref;

typedef struct {
  CFDictionaryRef (*copy_channels)(CFStringRef, CFStringRef, uint64_t, uint64_t, uint64_t);
  subscription_ref (*create_subscription)(void *, CFMutableDictionaryRef, CFMutableDictionaryRef *,
                                          uint64_t, CFTypeRef);
  CFDictionaryRef (*create_samples)(subscription_ref, CFMutableDictionaryRef, CFTypeRef);
  CFStringRef (*channel_name)(CFDictionaryRef);
  int64_t (*integer_value)(CFDictionaryRef, int);
} ioreport_api;

struct dcs_reader {
  ioreport_api api;
  subscription_ref subscription;
  CFMutableDictionaryRef subscribed;
  int expected[DCS_COLUMNS];
};

typedef struct {
  const char *column;
  const char *requester;  // NULL: the channel name is exactly the suffix
  const char *suffix;
} column_rule;

static const column_rule RULES[DCS_COLUMNS] = {
    {"total_rd", NULL, "DCS RD"},   {"total_wr", NULL, "DCS WR"},
    {"gpu_rd", "GFX", "DCS RD"},    {"gpu_wr", "GFX", "DCS WR"},
    {"pcpu_rd", "PCPU", "DCS RD"},  {"pcpu_wr", "PCPU", "DCS WR"},
    {"ecpu_rd", "ECPU", "DCS RD"},  {"ecpu_wr", "ECPU", "DCS WR"},
    {"display_rd", "DISP", "DCS RD"}, {"display_wr", "DISP", "DCS WR"},
    // What the GPU asks the memory side for. Caches on that side can answer part of it.
    {"gpu_asked_rd", "GFX", " RD"},
};

const char *dcs_column_name(int column) { return RULES[column].column; }

static int ends_with(const char *s, const char *suffix) {
  size_t a = strlen(s), b = strlen(suffix);
  return a >= b && strcmp(s + a - b, suffix) == 0;
}

static int column_for(const char *name) {
  for (int i = 0; i < DCS_COLUMNS; i++) {
    const column_rule *r = &RULES[i];
    if (r->requester == NULL ? strcmp(name, r->suffix) == 0
                             : strstr(name, r->requester) != NULL && ends_with(name, r->suffix)) {
      return i;
    }
  }
  return -1;
}

static int load_api(ioreport_api *api, char *err, size_t err_len) {
  void *lib = dlopen("/usr/lib/libIOReport.dylib", RTLD_NOW);
  if (lib == NULL) {
    snprintf(err, err_len, "cannot load libIOReport: %s", dlerror());
    return -1;
  }
  const struct { const char *name; void **slot; } symbols[] = {
      {"IOReportCopyChannelsInGroup", (void **)&api->copy_channels},
      {"IOReportCreateSubscription", (void **)&api->create_subscription},
      {"IOReportCreateSamples", (void **)&api->create_samples},
      {"IOReportChannelGetChannelName", (void **)&api->channel_name},
      {"IOReportSimpleGetIntegerValue", (void **)&api->integer_value},
  };
  for (size_t i = 0; i < sizeof symbols / sizeof *symbols; i++) {
    *symbols[i].slot = dlsym(lib, symbols[i].name);
    if (*symbols[i].slot == NULL) {
      snprintf(err, err_len, "libIOReport has no symbol %s", symbols[i].name);
      return -1;
    }
  }
  return 0;
}

static int channel_name(const ioreport_api *api, CFDictionaryRef channel, char *out, size_t len) {
  CFStringRef name = api->channel_name(channel);
  return name != NULL && CFStringGetCString(name, out, (CFIndex)len, kCFStringEncodingUTF8);
}

static CFArrayRef channel_array(CFDictionaryRef group) {
  return group == NULL ? NULL : CFDictionaryGetValue(group, CFSTR("IOReportChannels"));
}

static CFDictionaryRef copy_group(const ioreport_api *api, char *err, size_t err_len) {
  CFDictionaryRef group = api->copy_channels(CFSTR("AMC Stats"), NULL, 0, 0, 0);
  if (channel_array(group) == NULL) {
    snprintf(err, err_len, "no \"AMC Stats\" counters on this machine (expected on M1-M4 only)");
    if (group != NULL) CFRelease(group);
    return NULL;
  }
  return group;
}

dcs_reader *dcs_open(char *err, size_t err_len) {
  dcs_reader *reader = calloc(1, sizeof *reader);
  if (reader == NULL) {
    snprintf(err, err_len, "out of memory");
    return NULL;
  }
  if (load_api(&reader->api, err, err_len) != 0) {
    free(reader);
    return NULL;
  }
  CFDictionaryRef group = copy_group(&reader->api, err, err_len);
  if (group == NULL) {
    free(reader);
    return NULL;
  }

  // Subscribe only to the channels we report: fewer channels make each read cheaper.
  CFArrayRef all = channel_array(group);
  CFMutableArrayRef wanted = CFArrayCreateMutable(NULL, 0, &kCFTypeArrayCallBacks);
  char name[128];
  for (CFIndex i = 0; i < CFArrayGetCount(all); i++) {
    CFDictionaryRef channel = CFArrayGetValueAtIndex(all, i);
    int column = channel_name(&reader->api, channel, name, sizeof name) ? column_for(name) : -1;
    if (column >= 0) {
      CFArrayAppendValue(wanted, channel);
      reader->expected[column]++;
    }
  }
  CFMutableDictionaryRef request = CFDictionaryCreateMutableCopy(NULL, 0, group);
  CFDictionarySetValue(request, CFSTR("IOReportChannels"), wanted);
  CFRelease(wanted);
  CFRelease(group);

  for (int i = 0; i < DCS_COLUMNS; i++) {
    int is_total = RULES[i].requester == NULL;
    if (reader->expected[i] == 0 || (is_total && reader->expected[i] != 1)) {
      snprintf(err, err_len, "counter for %s: found %d channels", RULES[i].column,
               reader->expected[i]);
      CFRelease(request);
      free(reader);
      return NULL;
    }
  }
  reader->subscription =
      reader->api.create_subscription(NULL, request, &reader->subscribed, 0, NULL);
  CFRelease(request);
  if (reader->subscription == NULL || reader->subscribed == NULL) {
    snprintf(err, err_len, "IOReport refused the subscription");
    dcs_close(reader);
    return NULL;
  }
  return reader;
}

int dcs_read(dcs_reader *reader, dcs_sample *out) {
  uint64_t start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
  CFDictionaryRef samples =
      reader->api.create_samples(reader->subscription, reader->subscribed, NULL);
  uint64_t end = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
  CFArrayRef channels = channel_array(samples);
  if (channels == NULL) {
    if (samples != NULL) CFRelease(samples);
    return -1;
  }
  memset(out, 0, sizeof *out);
  out->t_ns = start + (end - start) / 2;
  out->call_ns = end - start;
  int seen[DCS_COLUMNS] = {0};
  char name[128];
  for (CFIndex i = 0; i < CFArrayGetCount(channels); i++) {
    CFDictionaryRef channel = CFArrayGetValueAtIndex(channels, i);
    int column = channel_name(&reader->api, channel, name, sizeof name) ? column_for(name) : -1;
    if (column >= 0) {
      out->bytes[column] += reader->api.integer_value(channel, 0);
      seen[column]++;
    }
  }
  CFRelease(samples);
  // A counter that silently vanished must not be reported as zero traffic.
  return memcmp(seen, reader->expected, sizeof seen) == 0 ? 0 : -1;
}

void dcs_close(dcs_reader *reader) {
  if (reader == NULL) return;
  if (reader->subscribed != NULL) CFRelease(reader->subscribed);
  if (reader->subscription != NULL) CFRelease(reader->subscription);
  free(reader);
}

int dcs_list(FILE *out, char *err, size_t err_len) {
  ioreport_api api;
  if (load_api(&api, err, err_len) != 0) return -1;
  CFDictionaryRef group = copy_group(&api, err, err_len);
  if (group == NULL) return -1;
  CFArrayRef channels = channel_array(group);
  char name[128];
  for (CFIndex i = 0; i < CFArrayGetCount(channels); i++) {
    if (channel_name(&api, CFArrayGetValueAtIndex(channels, i), name, sizeof name)) {
      int column = column_for(name);
      fprintf(out, "%s\t%s\n", name, column >= 0 ? RULES[column].column : "-");
    }
  }
  CFRelease(group);
  return 0;
}

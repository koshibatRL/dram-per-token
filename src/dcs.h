// Reads cumulative DRAM traffic counters (IOReport "AMC Stats") on Apple M1-M4.
#ifndef DCS_H
#define DCS_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

enum { DCS_COLUMNS = 11 };

typedef struct dcs_reader dcs_reader;

typedef struct {
  uint64_t t_ns;               // CLOCK_UPTIME_RAW, midpoint of the read call
  uint64_t call_ns;            // how long the read call took
  int64_t bytes[DCS_COLUMNS];  // cumulative bytes, in dcs_column_name() order
} dcs_sample;

const char *dcs_column_name(int column);

// Returns NULL and fills err when a required counter is unavailable.
dcs_reader *dcs_open(char *err, size_t err_len);
// Returns 0 on success.
int dcs_read(dcs_reader *reader, dcs_sample *out);
void dcs_close(dcs_reader *reader);

// Prints every channel in the "AMC Stats" group. Returns 0 on success.
int dcs_list(FILE *out, char *err, size_t err_len);

#endif

#ifndef A7R4_SHUTTER_SFX_H
#define A7R4_SHUTTER_SFX_H

#include <stdint.h>

#define A7R4_SFX_BUILTIN_CNT  1
#define A7R4_SFX_MAX_SD_FILES 16
#define A7R4_SFX_MAX_TOTAL    (A7R4_SFX_BUILTIN_CNT + A7R4_SFX_MAX_SD_FILES)

#define A7R4_SFX_MODE_OFF     0
#define A7R4_SFX_MODE_MECH    1
#define A7R4_SFX_MODE_ESHUT   2
#define A7R4_SFX_MODE_BOTH    3

int  a7r4_shutter_sfx_install(void);
void a7r4_shutter_sfx_uninstall(void);

void a7r4_shutter_sfx_set_mode(int mode);
int  a7r4_shutter_sfx_get_mode(void);
void a7r4_shutter_sfx_set_enabled(int on);
int  a7r4_shutter_sfx_get_enabled(void);

int  a7r4_shutter_sfx_is_eshutter(void);
void a7r4_shutter_sfx_refresh_state(void);

int  a7r4_shutter_sfx_rescan_sd(void);
int  a7r4_shutter_sfx_rescan_sd_sync(void);
int  a7r4_shutter_sfx_count(void);
int  a7r4_shutter_sfx_sd_count(void);
int  a7r4_shutter_sfx_get_selected(void);
int  a7r4_shutter_sfx_select(int idx);
const char *a7r4_shutter_sfx_name(int idx);

void a7r4_shutter_sfx_set_volume(int level);
int  a7r4_shutter_sfx_get_volume(void);

void a7r4_shutter_sfx_preview(void);
void a7r4_shutter_sfx_reset(void);
unsigned a7r4_shutter_sfx_shot_count(void);

int  a7r4_shutter_sfx_read_sd_file(const char *rel_path, uint8_t *buf, unsigned cap);

int  a7r4_backup_write_blob(unsigned long id, const void *buf, unsigned long size);
int  a7r4_backup_read_word(unsigned long id, unsigned long *out);

#endif /* A7R4_SHUTTER_SFX_H */

#ifndef A7R4_NEWMENU_H
#define A7R4_NEWMENU_H

/*
 * Sony A7R5-style vertical 3-column menu UI + Main Status Dashboard
 * for Sony ILCE-7RM4 (FW 1.20), rendered directly on the 640x480 RGBA4444
 * display surface with dual touch + physical key control, live native
 * CmnViewProcessDataMgr read/write, 1-click native subpage jump, and
 * /tmp/a7r4_menu.cfg Favorites persistence.
 */
int  a7r4_newmenu_install(void);
void a7r4_newmenu_remove(void);

/* Periodic tick called on a7r4_worker thread (~15ms cadence). */
void a7r4_newmenu_tick(void);

/* Called synchronously on Sony's QID_INPUT_MAIN thread (weak hook in a7r4_input.c). */
void a7r4_newmenu_main_tick(void);
int  a7r4_newmenu_on_input_key(unsigned key_code, unsigned status);

/* Enable/disable MENU key hijack (stock menu + Tab 7 always remain intact). */
void a7r4_newmenu_set_enabled(int enable);
int  a7r4_newmenu_get_enabled(void);
int  a7r4_newmenu_is_open(void);

#endif /* A7R4_NEWMENU_H */

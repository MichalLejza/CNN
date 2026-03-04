#ifndef CONFIG_H
#define CONFIG_H

#include <stdio.h>

/* =============================================================================
 * CONFIG.H
 * Wczytywanie konfiguracji sieci neuronowej z pliku JSON.
 *
 * Użycie:
 *   Config *cfg = config_load("config.json");
 *   if (!cfg) { ... obsługa błędu ... }
 *   // używaj cfg->training.epochs, cfg->layers[i] itd.
 *   config_free(cfg);
 * =============================================================================
 */

/* Maksymalna liczba warstw w sieci */
#define CONFIG_MAX_LAYERS   32

/* Maksymalna długość ścieżki do pliku */
#define CONFIG_MAX_PATH    256

/* Maksymalna długość nazwy (typ warstwy, aktywacja, optimizer) */
#define CONFIG_MAX_NAME     32

/* =============================================================================
 * TYPY WARSTW I AKTYWACJI
 * ========================================================================== */

typedef enum {
    LAYER_CONV,
    LAYER_MAXPOOL,
    LAYER_FLATTEN,
    LAYER_DENSE,
    LAYER_UNKNOWN
} LayerType;

typedef enum {
    ACTIVATION_RELU,
    ACTIVATION_SOFTMAX,
    ACTIVATION_NONE
} ActivationType;

/* =============================================================================
 * KONFIGURACJA POJEDYNCZEJ WARSTWY
 * ========================================================================== */

typedef struct {
    LayerType      type;
    ActivationType activation;

    /* Conv2D */
    int filters;
    int kernel_size;
    int stride;
    int padding;

    /* MaxPool */
    int pool_size;
    /* stride — pole współdzielone z Conv */

    /* Dense */
    int units;
} LayerConfig;

/* =============================================================================
 * KONFIGURACJA TRENINGU
 * ========================================================================== */

typedef struct {
    int   epochs;
    int   batch_size;
    float learning_rate;
    char  optimizer[CONFIG_MAX_NAME];   /* "adam" lub "sgd" */
    int   save_best_only;               /* 1 = zapisuj tylko najlepszy model */
    int   early_stopping_patience;      /* 0 = wyłączone */
} TrainingConfig;

/* =============================================================================
 * ŚCIEŻKI DO PLIKÓW
 * ========================================================================== */

typedef struct {
    char train_images[CONFIG_MAX_PATH];
    char train_labels[CONFIG_MAX_PATH];
    char test_images[CONFIG_MAX_PATH];
    char test_labels[CONFIG_MAX_PATH];
    char weights_save[CONFIG_MAX_PATH];
    char weights_load[CONFIG_MAX_PATH];
    char log_file[CONFIG_MAX_PATH];
} PathsConfig;

/* =============================================================================
 * GŁÓWNA STRUKTURA KONFIGURACJI
 * ========================================================================== */

typedef struct {
    TrainingConfig training;
    PathsConfig    paths;
    LayerConfig    layers[CONFIG_MAX_LAYERS];
    int            num_layers;
} Config;

/* =============================================================================
 * API
 * ========================================================================== */

/*
 * config_load — wczytuje konfigurację z pliku JSON.
 *
 * Parametry:
 *   path — ścieżka do pliku config.json (np. podana przez CLI)
 *
 * Zwraca:
 *   Wskaźnik na nową strukturę Config lub NULL jeśli błąd.
 *   Wywołujący jest odpowiedzialny za zwolnienie pamięci (config_free).
 */
Config* config_load(const char *path);

/*
 * config_free — zwalnia pamięć zajmowaną przez konfigurację.
 */
void config_free(Config *cfg);

/*
 * config_print — wypisuje całą konfigurację na stdout.
 * Przydatne do weryfikacji poprawności wczytanych danych.
 */
void config_print(const Config *cfg);

/*
 * config_validate — sprawdza poprawność konfiguracji.
 * Weryfikuje czy wartości są w sensownych zakresach.
 *
 * Zwraca: 1 jeśli konfiguracja jest poprawna, 0 jeśli nie.
 */
int config_validate(const Config *cfg);

/*
 * layer_type_str — zwraca nazwę typu warstwy jako string.
 * Używane przy wypisywaniu konfiguracji.
 */
const char* layer_type_str(LayerType type);

/*
 * activation_str — zwraca nazwę aktywacji jako string.
 */
const char* activation_str(ActivationType type);

#endif /* CONFIG_H */
#include "config.h"
#include "cJSON.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>


static char* read_file(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "[config_load] Błąd: nie można otworzyć pliku '%s'\n", path);
        return NULL;
    }

    /* Sprawdzamy rozmiar pliku */
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    rewind(f);

    if (size <= 0) {
        fprintf(stderr, "[config_load] Błąd: plik '%s' jest pusty\n", path);
        fclose(f);
        return NULL;
    }

    /* Alokujemy bufor i wczytujemy zawartość */
    char *buffer = (char*)malloc((size_t)size + 1);
    if (!buffer) {
        fprintf(stderr, "[config_load] Błąd: brak pamięci na wczytanie pliku\n");
        fclose(f);
        return NULL;
    }

    fread(buffer, 1, (size_t)size, f);
    buffer[size] = '\0';
    fclose(f);

    return buffer;
}

/*
 * parse_layer_type — konwertuje string na enum LayerType.
 */
static LayerType parse_layer_type(const char *str) {
    if (!str)                        return LAYER_UNKNOWN;
    if (strcmp(str, "conv")    == 0) return LAYER_CONV;
    if (strcmp(str, "maxpool") == 0) return LAYER_MAXPOOL;
    if (strcmp(str, "flatten") == 0) return LAYER_FLATTEN;
    if (strcmp(str, "dense")   == 0) return LAYER_DENSE;

    fprintf(stderr, "[config] Ostrzeżenie: nieznany typ warstwy '%s'\n", str);
    return LAYER_UNKNOWN;
}

/*
 * parse_activation — konwertuje string na enum ActivationType.
 */
static ActivationType parse_activation(const char *str) {
    if (!str)                          return ACTIVATION_NONE;
    if (strcmp(str, "relu")    == 0)   return ACTIVATION_RELU;
    if (strcmp(str, "softmax") == 0)   return ACTIVATION_SOFTMAX;
    if (strcmp(str, "none")    == 0)   return ACTIVATION_NONE;

    fprintf(stderr, "[config] Ostrzeżenie: nieznana aktywacja '%s', używam NONE\n", str);
    return ACTIVATION_NONE;
}

/*
 * get_string — bezpieczne pobieranie stringa z obiektu cJSON.
 * Jeśli pole nie istnieje, zostawia dst bez zmian.
 */
static void get_string(const cJSON *obj, const char *key, char *dst, int max_len) {
    cJSON *item = cJSON_GetObjectItem(obj, key);
    if (item && cJSON_IsString(item)) {
        strncpy(dst, item->valuestring, (size_t)max_len - 1);
        dst[max_len - 1] = '\0';
    }
}

/*
 * get_int — bezpieczne pobieranie inta z obiektu cJSON.
 * Jeśli pole nie istnieje, zwraca wartość domyślną.
 */
static int get_int(const cJSON *obj, const char *key, int default_val) {
    cJSON *item = cJSON_GetObjectItem(obj, key);
    if (item && cJSON_IsNumber(item)) return item->valueint;
    return default_val;
}

/*
 * get_float — bezpieczne pobieranie floata z obiektu cJSON.
 */
static float get_float(const cJSON *obj, const char *key, float default_val) {
    cJSON *item = cJSON_GetObjectItem(obj, key);
    if (item && cJSON_IsNumber(item)) return (float)item->valuedouble;
    return default_val;
}

/*
 * get_bool — bezpieczne pobieranie wartości bool z obiektu cJSON.
 */
static int get_bool(const cJSON *obj, const char *key, int default_val) {
    cJSON *item = cJSON_GetObjectItem(obj, key);
    if (item) {
        if (cJSON_IsTrue(item))  return 1;
        if (cJSON_IsFalse(item)) return 0;
        if (cJSON_IsNumber(item)) return item->valueint != 0;
    }
    return default_val;
}

/* =============================================================================
 * PARSOWANIE SEKCJI
 * ========================================================================== */

static void parse_training(const cJSON *root, TrainingConfig *out) {
    cJSON *section = cJSON_GetObjectItem(root, "training");
    if (!section) {
        fprintf(stderr, "[config] Ostrzeżenie: brak sekcji 'training', używam wartości domyślnych\n");
        /* Wartości domyślne */
        out->epochs                   = 10;
        out->batch_size               = 32;
        out->learning_rate            = 0.001f;
        out->save_best_only           = 1;
        out->early_stopping_patience  = 0;
        strncpy(out->optimizer, "adam", CONFIG_MAX_NAME);
        return;
    }

    out->epochs                  = get_int(section,   "epochs",                   10);
    out->batch_size              = get_int(section,   "batch_size",               32);
    out->learning_rate           = get_float(section, "learning_rate",         0.001f);
    out->save_best_only          = get_bool(section,  "save_best_only",             1);
    out->early_stopping_patience = get_int(section,   "early_stopping_patience",    0);
    get_string(section, "optimizer", out->optimizer, CONFIG_MAX_NAME);
}

static void parse_paths(const cJSON *root, PathsConfig *out) {
    cJSON *section = cJSON_GetObjectItem(root, "paths");
    if (!section) {
        fprintf(stderr, "[config] Ostrzeżenie: brak sekcji 'paths', używam wartości domyślnych\n");
        strncpy(out->train_images, "data/train-images.idx3-ubyte", CONFIG_MAX_PATH);
        strncpy(out->train_labels, "data/train-labels.idx1-ubyte", CONFIG_MAX_PATH);
        strncpy(out->test_images,  "data/t10k-images.idx3-ubyte",  CONFIG_MAX_PATH);
        strncpy(out->test_labels,  "data/t10k-labels.idx1-ubyte",  CONFIG_MAX_PATH);
        strncpy(out->weights_save, "models/weights.bin",           CONFIG_MAX_PATH);
        strncpy(out->weights_load, "models/weights.bin",           CONFIG_MAX_PATH);
        strncpy(out->log_file,     "logs/training.log",            CONFIG_MAX_PATH);
        return;
    }

    get_string(section, "train_images", out->train_images, CONFIG_MAX_PATH);
    get_string(section, "train_labels", out->train_labels, CONFIG_MAX_PATH);
    get_string(section, "test_images",  out->test_images,  CONFIG_MAX_PATH);
    get_string(section, "test_labels",  out->test_labels,  CONFIG_MAX_PATH);
    get_string(section, "weights_save", out->weights_save, CONFIG_MAX_PATH);
    get_string(section, "weights_load", out->weights_load, CONFIG_MAX_PATH);
    get_string(section, "log_file",     out->log_file,     CONFIG_MAX_PATH);
}

static int parse_architecture(const cJSON *root, Config *cfg) {
    cJSON *arch = cJSON_GetObjectItem(root, "architecture");
    if (!arch || !cJSON_IsArray(arch)) {
        fprintf(stderr, "[config] Błąd: brak sekcji 'architecture' lub nie jest tablicą\n");
        return 0;
    }

    cfg->num_layers = 0;
    cJSON *layer_json;

    cJSON_ArrayForEach(layer_json, arch) {
        if (cfg->num_layers >= CONFIG_MAX_LAYERS) {
            fprintf(stderr, "[config] Ostrzeżenie: przekroczono limit %d warstw, reszta zignorowana\n",
                    CONFIG_MAX_LAYERS);
            break;
        }

        LayerConfig *lc = &cfg->layers[cfg->num_layers];

        /* Zerujemy strukturę — domyślne wartości to 0 */
        memset(lc, 0, sizeof(LayerConfig));

        /* Typ warstwy — pole obowiązkowe */
        cJSON *type_item = cJSON_GetObjectItem(layer_json, "type");
        if (!type_item || !cJSON_IsString(type_item)) {
            fprintf(stderr, "[config] Błąd: warstwa nr %d nie ma pola 'type'\n",
                    cfg->num_layers);
            return 0;
        }
        lc->type = parse_layer_type(type_item->valuestring);

        /* Aktywacja — opcjonalna, domyślnie NONE */
        cJSON *act_item = cJSON_GetObjectItem(layer_json, "activation");
        lc->activation = act_item ? parse_activation(act_item->valuestring)
                                  : ACTIVATION_NONE;

        /* Pola zależne od typu warstwy */
        switch (lc->type) {
            case LAYER_CONV:
                lc->filters     = get_int(layer_json, "filters",     0);
                lc->kernel_size = get_int(layer_json, "kernel_size", 3);
                lc->stride      = get_int(layer_json, "stride",      1);
                lc->padding     = get_int(layer_json, "padding",     0);
                break;

            case LAYER_MAXPOOL:
                lc->pool_size = get_int(layer_json, "pool_size", 2);
                lc->stride    = get_int(layer_json, "stride",    2);
                break;

            case LAYER_DENSE:
                lc->units = get_int(layer_json, "units", 0);
                break;

            case LAYER_FLATTEN:
                /* Flatten nie ma parametrów */
                break;

            default:
                fprintf(stderr, "[config] Ostrzeżenie: nieznany typ warstwy nr %d\n",
                        cfg->num_layers);
                break;
        }

        cfg->num_layers++;
    }

    return 1;
}

/* =============================================================================
 * API PUBLICZNE
 * ========================================================================== */

Config* config_load(const char *path) {
    if (!path) {
        fprintf(stderr, "[config_load] Błąd: ścieżka jest NULL\n");
        return NULL;
    }

    /* Wczytaj plik do stringa */
    char *json_str = read_file(path);
    if (!json_str) return NULL;

    /* Parsuj JSON */
    cJSON *root = cJSON_Parse(json_str);
    free(json_str);

    if (!root) {
        const char *err = cJSON_GetErrorPtr();
        fprintf(stderr, "[config_load] Błąd parsowania JSON");
        if (err) fprintf(stderr, " (w okolicach: '%.20s')", err);
        fprintf(stderr, "\n");
        return NULL;
    }

    /* Alokuj strukturę konfiguracji */
    Config *cfg = (Config*)calloc(1, sizeof(Config));
    if (!cfg) {
        fprintf(stderr, "[config_load] Błąd: brak pamięci\n");
        cJSON_Delete(root);
        return NULL;
    }

    /* Parsuj sekcje */
    parse_training(root, &cfg->training);
    parse_paths(root, &cfg->paths);

    if (!parse_architecture(root, cfg)) {
        config_free(cfg);
        cJSON_Delete(root);
        return NULL;
    }

    cJSON_Delete(root);
    return cfg;
}

void config_free(Config *cfg) {
    if (!cfg) return;
    free(cfg);
}

void config_print(const Config *cfg) {
    if (!cfg) {
        printf("[config_print] NULL\n");
        return;
    }

    printf("╔══════════════════════════════════════╗\n");
    printf("║         KONFIGURACJA SIECI           ║\n");
    printf("╚══════════════════════════════════════╝\n");

    /* Training */
    printf("\n[Training]\n");
    printf("  Epochs:             %d\n",   cfg->training.epochs);
    printf("  Batch size:         %d\n",   cfg->training.batch_size);
    printf("  Learning rate:      %.6f\n", cfg->training.learning_rate);
    printf("  Optimizer:          %s\n",   cfg->training.optimizer);
    printf("  Save best only:     %s\n",   cfg->training.save_best_only ? "tak" : "nie");
    printf("  Early stopping:     ");
    if (cfg->training.early_stopping_patience > 0)
        printf("patience=%d\n", cfg->training.early_stopping_patience);
    else
        printf("wyłączone\n");

    /* Paths */
    printf("\n[Ścieżki]\n");
    printf("  Train images:  %s\n", cfg->paths.train_images);
    printf("  Train labels:  %s\n", cfg->paths.train_labels);
    printf("  Test images:   %s\n", cfg->paths.test_images);
    printf("  Test labels:   %s\n", cfg->paths.test_labels);
    printf("  Weights save:  %s\n", cfg->paths.weights_save);
    printf("  Weights load:  %s\n", cfg->paths.weights_load);
    printf("  Log file:      %s\n", cfg->paths.log_file);

    /* Architecture */
    printf("\n[Architektura — %d warstw]\n", cfg->num_layers);
    for (int i = 0; i < cfg->num_layers; i++) {
        const LayerConfig *lc = &cfg->layers[i];
        printf("  [%d] %-8s", i, layer_type_str(lc->type));

        switch (lc->type) {
            case LAYER_CONV:
                printf(" filters=%d  kernel=%d  stride=%d  padding=%d  act=%s",
                       lc->filters, lc->kernel_size, lc->stride,
                       lc->padding, activation_str(lc->activation));
                break;
            case LAYER_MAXPOOL:
                printf(" pool=%d  stride=%d",
                       lc->pool_size, lc->stride);
                break;
            case LAYER_DENSE:
                printf(" units=%d  act=%s",
                       lc->units, activation_str(lc->activation));
                break;
            case LAYER_FLATTEN:
                break;
            default:
                break;
        }
        printf("\n");
    }
    printf("\n");
}

int config_validate(const Config *cfg) {
    if (!cfg) {
        fprintf(stderr, "[config_validate] Błąd: NULL\n");
        return 0;
    }

    int ok = 1;

    /* Walidacja treningu */
    if (cfg->training.epochs <= 0) {
        fprintf(stderr, "[config_validate] Błąd: epochs musi być > 0 (jest %d)\n",
                cfg->training.epochs);
        ok = 0;
    }
    if (cfg->training.batch_size <= 0) {
        fprintf(stderr, "[config_validate] Błąd: batch_size musi być > 0 (jest %d)\n",
                cfg->training.batch_size);
        ok = 0;
    }
    if (cfg->training.learning_rate <= 0.0f) {
        fprintf(stderr, "[config_validate] Błąd: learning_rate musi być > 0 (jest %f)\n",
                cfg->training.learning_rate);
        ok = 0;
    }

    /* Walidacja architektury */
    if (cfg->num_layers == 0) {
        fprintf(stderr, "[config_validate] Błąd: architektura nie ma żadnych warstw\n");
        ok = 0;
    }

    /* Ostatnia warstwa powinna mieć softmax */
    if (cfg->num_layers > 0) {
        const LayerConfig *last = &cfg->layers[cfg->num_layers - 1];
        if (last->activation != ACTIVATION_SOFTMAX) {
            fprintf(stderr, "[config_validate] Ostrzeżenie: ostatnia warstwa nie ma aktywacji softmax\n");
        }
    }

    for (int i = 0; i < cfg->num_layers; i++) {
        const LayerConfig *lc = &cfg->layers[i];
        if (lc->type == LAYER_CONV && lc->filters <= 0) {
            fprintf(stderr, "[config_validate] Błąd: warstwa Conv nr %d ma filters=%d\n",
                    i, lc->filters);
            ok = 0;
        }
        if (lc->type == LAYER_DENSE && lc->units <= 0) {
            fprintf(stderr, "[config_validate] Błąd: warstwa Dense nr %d ma units=%d\n",
                    i, lc->units);
            ok = 0;
        }
    }

    return ok;
}

const char* layer_type_str(LayerType type) {
    switch (type) {
        case LAYER_CONV:    return "Conv2D";
        case LAYER_MAXPOOL: return "MaxPool";
        case LAYER_FLATTEN: return "Flatten";
        case LAYER_DENSE:   return "Dense";
        default:            return "Unknown";
    }
}

const char* activation_str(ActivationType type) {
    switch (type) {
        case ACTIVATION_RELU:    return "relu";
        case ACTIVATION_SOFTMAX: return "softmax";
        case ACTIVATION_NONE:    return "none";
        default:                 return "unknown";
    }
}
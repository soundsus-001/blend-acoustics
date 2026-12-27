#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/*
 * Optional native reflection-path generator for Blend Acoustics.
 * The Python fallback has the same bounds and is used when this library is
 * not available for the host platform.
 *
 * indices uses a fixed max_depth stride per sequence. lengths contains the
 * valid prefix length for each sequence.
 */

typedef struct {
    int surface_count;
    int max_depth;
    int max_paths;
    int *lengths;
    int *indices;
    int *count;
    int *current;
} EnumContext;

static uint64_t random_next(uint64_t *state) {
    uint64_t value = *state;
    value ^= value >> 12;
    value ^= value << 25;
    value ^= value >> 27;
    *state = value;
    return value * UINT64_C(2685821657736338717);
}

static int random_below(uint64_t *state, int limit) {
    if (limit <= 1) {
        return 0;
    }
    return (int)(random_next(state) % (uint64_t)limit);
}

static int add_sequence(EnumContext *context, const int *sequence, int depth) {
    if (*context->count >= context->max_paths) {
        return 0;
    }
    int index = *context->count;
    context->lengths[index] = depth;
    memcpy(context->indices + index * context->max_depth, sequence,
           (size_t)depth * sizeof(int));
    *context->count = index + 1;
    return 1;
}

static int sequence_exists(EnumContext *context, const int *sequence, int depth) {
    for (int index = 0; index < *context->count; ++index) {
        if (context->lengths[index] == depth &&
            memcmp(context->indices + index * context->max_depth, sequence,
                   (size_t)depth * sizeof(int)) == 0) {
            return 1;
        }
    }
    return 0;
}

static void enumerate_sequences(EnumContext *context, int depth, int target_depth) {
    if (*context->count >= context->max_paths) {
        return;
    }
    if (depth == target_depth) {
        add_sequence(context, context->current, depth);
        return;
    }
    for (int value = 0; value < context->surface_count; ++value) {
        if (depth > 0 && value == context->current[depth - 1]) {
            continue;
        }
        context->current[depth] = value;
        enumerate_sequences(context, depth + 1, target_depth);
        if (*context->count >= context->max_paths) {
            return;
        }
    }
}

static int possible_sequence_count(int surface_count, int max_depth, int max_paths) {
    int possible = 0;
    for (int depth = 2; depth <= max_depth; ++depth) {
        int term = surface_count;
        for (int index = 1; index < depth; ++index) {
            if (term > max_paths / (surface_count - 1)) {
                term = max_paths + 1;
                break;
            }
            term *= surface_count - 1;
        }
        if (possible > max_paths - term) {
            return max_paths + 1;
        }
        possible += term;
        if (possible > max_paths) {
            return possible;
        }
    }
    return possible;
}

int ba_reflection_sequences(
    int surface_count,
    int max_depth,
    int max_paths,
    uint64_t seed,
    int *lengths,
    int *indices,
    int capacity
) {
    if (surface_count <= 0 || max_depth <= 0 || max_paths <= 0 ||
        lengths == NULL || indices == NULL || capacity < max_paths) {
        return -1;
    }
    /* Keep recursion depth and temporary buffers bounded even when callers
       use the C API directly instead of the validated Python wrapper. */
    if (surface_count > 65536 || max_depth > 64 || max_paths > 8192) {
        return -1;
    }
    EnumContext context;
    context.surface_count = surface_count;
    context.max_depth = max_depth;
    context.max_paths = max_paths;
    context.lengths = lengths;
    context.indices = indices;
    context.count = &(int){0};
    context.current = (int *)malloc((size_t)max_depth * sizeof(int));
    if (context.current == NULL) {
        return -1;
    }
    *context.count = 0;
    uint64_t random_state = seed ? seed : UINT64_C(0x9e3779b97f4a7c15);

    int *choices = NULL;
    if (surface_count > max_paths) {
        choices = (int *)malloc((size_t)surface_count * sizeof(int));
        if (choices == NULL) {
            free(context.current);
            return -1;
        }
        for (int index = 0; index < surface_count; ++index) {
            choices[index] = index;
        }
        for (int index = 0; index < max_paths; ++index) {
            int selected = index + random_below(&random_state, surface_count - index);
            int temporary = choices[index];
            choices[index] = choices[selected];
            choices[selected] = temporary;
            int sequence[1] = {choices[index]};
            add_sequence(&context, sequence, 1);
        }
    } else {
        for (int index = 0; index < surface_count && index < max_paths; ++index) {
            int sequence[1] = {index};
            add_sequence(&context, sequence, 1);
        }
    }
    free(choices);

    if (surface_count <= 1 || max_depth <= 1 || *context.count >= max_paths) {
        free(context.current);
        return *context.count;
    }

    if (possible_sequence_count(surface_count, max_depth, max_paths) <= max_paths) {
        for (int depth = 2; depth <= max_depth && *context.count < max_paths; ++depth) {
            enumerate_sequences(&context, 0, depth);
        }
        free(context.current);
        return *context.count;
    }

    int max_attempts = max_paths * 80;
    int attempts = 0;
    int batch_size = max_paths * 4;
    int *candidates = (int *)malloc((size_t)batch_size * (size_t)max_depth * sizeof(int));
    int *candidate_lengths = (int *)malloc((size_t)batch_size * sizeof(int));
    int *order = (int *)malloc((size_t)batch_size * sizeof(int));
    if (candidates == NULL || candidate_lengths == NULL || order == NULL) {
        free(context.current);
        free(candidates);
        free(candidate_lengths);
        free(order);
        return *context.count;
    }

    while (*context.count < max_paths && attempts < max_attempts) {
        int current_batch = batch_size;
        if (current_batch > max_attempts - attempts) {
            current_batch = max_attempts - attempts;
        }
        attempts += current_batch;
        int valid = 0;
        for (int item = 0; item < current_batch; ++item) {
            int depth = 2 + random_below(&random_state, max_depth - 1);
            int previous = -1;
            int is_valid = 1;
            for (int index = 0; index < depth; ++index) {
                int value = random_below(&random_state, surface_count);
                if (index > 0 && value == previous) {
                    is_valid = 0;
                }
                candidates[valid * max_depth + index] = value;
                previous = value;
            }
            candidate_lengths[valid] = is_valid ? depth : 0;
            ++valid;
        }
        for (int index = 0; index < valid; ++index) {
            order[index] = index;
        }
        for (int index = valid - 1; index > 0; --index) {
            int selected = random_below(&random_state, index + 1);
            int temporary = order[index];
            order[index] = order[selected];
            order[selected] = temporary;
        }
        for (int item = 0; item < valid; ++item) {
            int candidate = order[item];
            int depth = candidate_lengths[candidate];
            if (depth == 0) {
                continue;
            }
            int *sequence = candidates + candidate * max_depth;
            if (sequence_exists(&context, sequence, depth)) {
                continue;
            }
            add_sequence(&context, sequence, depth);
            if (*context.count >= max_paths) {
                break;
            }
        }
    }

    free(context.current);
    free(candidates);
    free(candidate_lengths);
    free(order);
    return *context.count;
}

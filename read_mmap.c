#include <windows.h>
#include <stdio.h>

#include <stdio.h>
#include <stdlib.h>
#include <windows.h>
#include <math.h>

typedef struct {
    int width;
    int height;
    int channels;
    unsigned char *data;
} Image;

typedef struct {
    int width;
    int height;
    unsigned char *data;
} Mask;

#define MIN(a,b) ((a) < (b) ? (a) : (b))
#define MAX(a,b) ((a) > (b) ? (a) : (b))
static inline unsigned char mask_val(Mask *mask, int row, int col) {
    return mask->data[row * mask->width + col];
}
static inline unsigned char* pixel_ptr(Image *img, int row, int col) {
    return img->data + (row * img->width + col) * img->channels;
}
static inline int clamp_int(int v, int lo, int hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

/*
 Detect pattern: [flat baseline (3)] -> [spike/dip (<=8)] -> [flat return (3)]
 Returns 1 and fills indices (baseline_end, spike_start, spike_end, return_start) if found,
 otherwise returns 0.
*/
int detect_jump_pattern(float *intensities, int n, int variation,
                        int *baseline_end, int *jump_start, int *jump_end, int *return_idx) {
    if (n < 7) return 0;

    // Try shortest spikes FIRST
    for (int spike_length = 1; spike_length <= 8; ++spike_length) {

        // Scan all baseline start positions
        for (int baseline_start = 0; baseline_start <= n - 7; ++baseline_start) {

            // ----- Check 3-pixel flat baseline -----
            int is_flat_baseline = 1;
            float max_intensity = 0.0f;

            for (int i = baseline_start; i < baseline_start + 2; ++i) {
                float d = fabsf(intensities[i + 1] - intensities[i]);
                if (d > (float)variation) {
                    is_flat_baseline = 0;
                    break;
                }
                if (d > max_intensity) max_intensity = d;
            }
            if (!is_flat_baseline) continue;

            int baseline_last = baseline_start + 2;
            float baseline_value = intensities[baseline_last];

            int spike_start = baseline_last + 1;
            int spike_end   = spike_start + spike_length - 1;

            // Need room for return pixels
            if (spike_end >= n - 3) continue;

            // ----- Check spike: at least one pixel deviates enough -----
            float threshold = MAX(max_intensity * 8.0f, 20.0f);
            int has_peak = 0;

            for (int s = spike_start; s <= spike_end; ++s) {
                if (fabsf(intensities[s] - baseline_value) >= threshold) {
                    has_peak = 1;
                    break;
                }
            }
            if (!has_peak) continue;

            // Find true peak value
            float peak_value = intensities[spike_start];
            float max_dev = fabsf(peak_value - baseline_value);

            for (int s = spike_start + 1; s <= spike_end; ++s) {
                float dev = fabsf(intensities[s] - baseline_value);
                if (dev > max_dev) {
                    max_dev = dev;
                    peak_value = intensities[s];
                }
            }

            // ----- Check return -----
            int return_start = spike_end + 1;
            if (return_start + 2 >= n) continue;

            float return_first_value = intensities[return_start];

            // Must be opposite direction of spike
            if (fabsf(return_first_value - peak_value) < threshold)
                continue;

            // Monotonic continuation? Reject.
            if ((baseline_value < peak_value && peak_value < return_first_value) ||
                (baseline_value > peak_value && peak_value > return_first_value)) {
                continue;
            }

            // Return must be flat
            int is_flat_return = 1;
            for (int i = return_start; i < return_start + 2; ++i) {
                if (fabsf(intensities[i + 1] - intensities[i]) > (float)variation) {
                    is_flat_return = 0;
                    break;
                }
            }
            if (!is_flat_return) continue;

            // ---------- FOUND BEST POSSIBLE MATCH ----------
            *baseline_end = baseline_last;
            *jump_start   = spike_start;
            *jump_end     = spike_end;
            *return_idx   = return_start;
            return 1;
        }
    }

    return 0;
}


/*
 Smooth horizontally (rows). Modifies img->data in-place.
 For each row, finds mask transitions and processes a window of start_col..end_col around a transition.
*/
void smooth_rows(Image *img, Mask *mask, int width, int height) {
    if (!img || !mask) return;
    int channels = img->channels;
    if (channels <= 0) return;

    // For each row
    for (int row = 0; row < height; ++row) {
        // find transitions in mask across this row
        for (int col = 1; col < width; ++col) {
            unsigned char prev = mask_val(mask, row, col - 1);
            unsigned char cur  = mask_val(mask, row, col);
            if (cur == prev) continue;

            int trans_col = col;
            int start_col = trans_col - 10;
            int end_col = trans_col + 10;
            if (start_col < 0 || end_col >= width) continue;

            int window_len = end_col - start_col + 1; // normally 21

            // Build intensities: mean over channels for each pixel in window
            float *intensities = (float*)malloc(sizeof(float) * window_len);
            if (!intensities) continue; // skip if allocation fails

            for (int wi = 0; wi < window_len; ++wi) {
                int actual_col = start_col + wi;
                unsigned char *p = pixel_ptr(img, row, actual_col);
                float sum = 0.0f;
                for (int ch = 0; ch < channels; ++ch) sum += (float)p[ch];
                intensities[wi] = sum / (float)channels;
            }

            int baseline_end_i = -1, jump_start_i = -1, jump_end_i = -1, return_i = -1;
            int found = detect_jump_pattern(intensities, window_len, 5,
                                            &baseline_end_i, &jump_start_i, &jump_end_i, &return_i);
            if (!found){
                found = detect_jump_pattern(intensities, window_len, 10,
                                            &baseline_end_i, &jump_start_i, &jump_end_i, &return_i);
            }
            if (found) {
                // Read baseline and return colors from the current image (before smoothing)
                unsigned char baseline_color[4]; // up to 4 channels (RGB/RGBA)
                unsigned char return_color[4];
                if (channels > 4) {
                    // allocate dynamic if necessary, but typical images are 1..4 channels
                }
                int baseline_col = start_col + baseline_end_i;
                int return_col = start_col + return_i;

                unsigned char *pb = pixel_ptr(img, row, baseline_col);
                unsigned char *pr = pixel_ptr(img, row, return_col);
                for (int ch = 0; ch < channels; ++ch) {
                    baseline_color[ch] = pb[ch];
                    return_color[ch] = pr[ch];
                }

                int num_jump_pixels = jump_end_i - jump_start_i + 1;
                if (num_jump_pixels > 0) {
                    for (int i = 0; i < num_jump_pixels; ++i) {
                        int pixel_idx = jump_start_i + i;
                        float dA = (float)(i + 1);
                        float dB = (float)(num_jump_pixels - i);

                        float wA = dA * dA;
                        float wB = dB * dB;

                        float weight_return = wA / (wA + wB);
                        float weight_baseline = wB / (wA + wB);

                        int actual_col = start_col + pixel_idx;
                        unsigned char *dest = pixel_ptr(img, row, actual_col);
                        for (int ch = 0; ch < channels; ++ch) {
                            float sm = weight_baseline * (float)baseline_color[ch] + weight_return * (float)return_color[ch];
                            int v = (int)roundf(sm);
                            dest[ch] = (unsigned char)clamp_int(v, 0, 255);
                        }
                    }
                }
            }

            free(intensities);
        } // col transitions
    } // rows
}

/*
 Smooth vertically (columns). Modifies img->data in-place.
 For each column, finds mask transitions and processes a window of start_row..end_row around a transition.
*/
void smooth_cols(Image *img, Mask *mask, int width, int height) {
    if (!img || !mask) return;
    int channels = img->channels;
    if (channels <= 0) return;

    // For each column
    for (int col = 0; col < width; ++col) {
        // find transitions in mask down this column
        for (int row = 1; row < height; ++row) {
            unsigned char prev = mask_val(mask, row - 1, col);
            unsigned char cur  = mask_val(mask, row, col);
            if (cur == prev) continue;

            int trans_row = row;
            int start_row = trans_row - 10;
            int end_row = trans_row + 10;
            if (start_row < 0 || end_row >= height) continue;

            int window_len = end_row - start_row + 1; // normally 21

            // Build intensities: mean over channels for each pixel in window (vertical)
            float *intensities = (float*)malloc(sizeof(float) * window_len);
            if (!intensities) continue;

            for (int wi = 0; wi < window_len; ++wi) {
                int actual_row = start_row + wi;
                unsigned char *p = pixel_ptr(img, actual_row, col);
                float sum = 0.0f;
                for (int ch = 0; ch < channels; ++ch) sum += (float)p[ch];
                intensities[wi] = sum / (float)channels;
            }

            int baseline_end_i = -1, jump_start_i = -1, jump_end_i = -1, return_i = -1;
            int found = detect_jump_pattern(intensities, window_len, 5,
                                            &baseline_end_i, &jump_start_i, &jump_end_i, &return_i);
            if (!found){
                found = detect_jump_pattern(intensities, window_len, 10,
                                            &baseline_end_i, &jump_start_i, &jump_end_i, &return_i);
            }

            if (found) {
                // Read baseline and return colors from the current image (before smoothing)
                unsigned char baseline_color[4];
                unsigned char return_color[4];

                int baseline_row = start_row + baseline_end_i;
                int return_row = start_row + return_i;

                unsigned char *pb = pixel_ptr(img, baseline_row, col);
                unsigned char *pr = pixel_ptr(img, return_row, col);
                for (int ch = 0; ch < channels; ++ch) {
                    baseline_color[ch] = pb[ch];
                    return_color[ch] = pr[ch];
                }

                int num_jump_pixels = jump_end_i - jump_start_i + 1;
                if (num_jump_pixels > 0) {
                    for (int i = 0; i < num_jump_pixels; ++i) {
                        int pixel_idx = jump_start_i + i;
                        float dA = (float)(i + 1);
                        float dB = (float)(num_jump_pixels - i);

                        float wA = dA * dA;
                        float wB = dB * dB;

                        float weight_return = wA / (wA + wB);
                        float weight_baseline = wB / (wA + wB);

                        int actual_row = start_row + pixel_idx;
                        unsigned char *dest = pixel_ptr(img, actual_row, col);
                        for (int ch = 0; ch < channels; ++ch) {
                            float sm = weight_baseline * (float)baseline_color[ch] + weight_return * (float)return_color[ch];
                            int v = (int)roundf(sm);
                            dest[ch] = (unsigned char)clamp_int(v, 0, 255);
                        }
                    }
                }
            }

            free(intensities);
        } // row transitions
    } // cols
}


int main() {
    // -------------------------
    // Load dimensions from dimensions.mmap
    // -------------------------
    
    HANDLE dimFile = CreateFileA(
        "dimensions.mmap", GENERIC_READ, 0, NULL,
        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL
    );
    if (dimFile == INVALID_HANDLE_VALUE) {
        printf("Failed to open dimensions.mmap\n");
        return 1;
    }

    HANDLE dimMap = CreateFileMappingA(
        dimFile, NULL, PAGE_READONLY, 0, 0, NULL
    );
    unsigned char *dimPtr = MapViewOfFile(dimMap, FILE_MAP_READ, 0, 0, 8);

    int width  = *(int*)(dimPtr + 0);
    int height = *(int*)(dimPtr + 4);

    UnmapViewOfFile(dimPtr);
    CloseHandle(dimMap);
    CloseHandle(dimFile);

    //printf("Dimensions: %d x %d\n", width, height);

    // -------------------------
    // IMAGE (RGB) FROM image.mmap
    // -------------------------
    HANDLE imgFile = CreateFileA(
        "image.mmap", GENERIC_READ | GENERIC_WRITE, 0, NULL,
        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL
    );
    if (imgFile == INVALID_HANDLE_VALUE) {
        printf("Failed to open image.mmap\n");
        return 1;
    }

    int imgSize = width * height * 3;

    HANDLE imgMap = CreateFileMappingA(
        imgFile, NULL, PAGE_READWRITE, 0, imgSize, NULL
    );

    unsigned char *imgPtr = MapViewOfFile(
        imgMap, FILE_MAP_ALL_ACCESS, 0, 0, imgSize
    );

    Image image = {
        .width = width,
        .height = height,
        .channels = 3,
        .data = imgPtr
    };

    // -------------------------
    // MASK (1 channel) FROM mask.mmap
    // -------------------------
    HANDLE maskFile = CreateFileA(
        "mask.mmap", GENERIC_READ | GENERIC_WRITE, 0, NULL,
        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL
    );
    if (maskFile == INVALID_HANDLE_VALUE) {
        printf("Failed to open mask.mmap\n");
        return 1;
    }

    int maskSize = width * height;   // single channel

    HANDLE maskMap = CreateFileMappingA(
        maskFile, NULL, PAGE_READWRITE, 0, maskSize, NULL
    );

    unsigned char *maskPtr = MapViewOfFile(
        maskMap, FILE_MAP_ALL_ACCESS, 0, 0, maskSize
    );

    Mask mask = {
        .width = width,
        .height = height,
        .data = maskPtr
    };

    // -------------------------
    // TEST PRINT
    // -------------------------
    //printf("Image first pixel: R=%d G=%d B=%d\n",

    //printf("Mask first value: %d\n", mask.data[0]);

    // -------------------------
    // CLEANUP
    // -------------------------
    smooth_cols(&image, &mask, width, height);
    smooth_rows(&image, &mask, width, height);  

    UnmapViewOfFile(imgPtr);
    CloseHandle(imgMap);
    CloseHandle(imgFile);

    UnmapViewOfFile(maskPtr);
    CloseHandle(maskMap);
    CloseHandle(maskFile);

    return 0;
}

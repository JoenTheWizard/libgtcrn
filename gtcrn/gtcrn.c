#include "gtcrn.h"
#include <math.h>

#define WINDOW_SIZE 512
#define N_FFT       512
#define HOP_SIZE    256

static void init_sqrt_hann_window(float *window, size_t n) {
    for (size_t i=0; i<n; ++i)
        window[i] = sqrtf(0.5f*(1.f-cosf(2.f * M_PI * i / (n-1))));
}

static int gtcrn_run_inference(GTCRN* gtcrn, const float *input_data,
        float *conv_cache, float *tra_cache, float *inter_cache,
        float *output_enh) {
    
    int64_t input_shape[4]       = {1,257,1,2};
    int64_t conv_cache_shape[5]  = {2,1,16,16,33};
    int64_t tra_cache_shape[5]   = {2,3,1,1,16};
    int64_t inter_cache_shape[4] = {2,1,33,16};

    const OrtApi* api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    OrtStatus *status = NULL;
    OrtMemoryInfo* mem_info = NULL;
    OrtValue* input_tensors[4] = {NULL, NULL, NULL, NULL};
    OrtValue* output_tensors[4] = {NULL, NULL, NULL, NULL};

    status = api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem_info);
    if (status) goto fail;

    status = api->CreateTensorWithDataAsOrtValue(mem_info, (void*)input_data, MIX_SHAPE * sizeof(float), input_shape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &input_tensors[0]);
    if (status) goto fail;
    status = api->CreateTensorWithDataAsOrtValue(mem_info, (void*)conv_cache, CONV_CACHE_SHAPE * sizeof(float), conv_cache_shape, 5, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &input_tensors[1]);
    if (status) goto fail;
    status = api->CreateTensorWithDataAsOrtValue(mem_info, (void*)tra_cache, TRA_CACHE_SHAPE * sizeof(float), tra_cache_shape, 5, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &input_tensors[2]);
    if (status) goto fail;
    status = api->CreateTensorWithDataAsOrtValue(mem_info, (void*)inter_cache, INTER_CACHE_SHAPE * sizeof(float), inter_cache_shape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &input_tensors[3]);
    if (status) goto fail;

    const char* input_names[4]  = {"mix", "conv_cache", "tra_cache", "inter_cache"};
    const char* output_names[4] = {"enh", "conv_cache_out", "tra_cache_out", "inter_cache_out"};

    status = api->Run(gtcrn->session, NULL, input_names, (const OrtValue* const*)input_tensors, 4, output_names, 4, output_tensors);
    if (status) {
        fprintf(stderr, "ONNX inference failed: %s\n", api->GetErrorMessage(status));
        goto fail;
    }

    float *enh_out = NULL;
    status = api->GetTensorMutableData(output_tensors[0], (void **)&enh_out);
    if (status) goto fail;
    memcpy(output_enh, enh_out, sizeof(float)*MIX_SHAPE);

    /* NOTE: error is returned if status pointer is valid, for the caches we ignore this
     * but this might need to be changed to ensure all cache values update during streaming */
    float *tmp = NULL;
    status = api->GetTensorMutableData(output_tensors[1], (void **)&tmp);
    if (!status) memcpy(conv_cache, tmp, sizeof(float) * CONV_CACHE_SHAPE);

    status = api->GetTensorMutableData(output_tensors[2], (void **)&tmp);
    if (!status) memcpy(tra_cache, tmp, sizeof(float) * TRA_CACHE_SHAPE);

    status = api->GetTensorMutableData(output_tensors[3], (void **)&tmp);
    if (!status) memcpy(inter_cache, tmp, sizeof(float) * INTER_CACHE_SHAPE);

    for (int i=0; i<4; ++i) if (output_tensors[i]) api->ReleaseValue(output_tensors[i]);
    for (int i=0; i<4; ++i) if (input_tensors[i]) api->ReleaseValue(input_tensors[i]);
    if (mem_info) api->ReleaseMemoryInfo(mem_info);

    return 0;
fail:
    fprintf(stderr, "[-] Error in gtcrn_run_inference\n");
    if (status) api->ReleaseStatus(status);
    for (int i=0; i<4; ++i) if (output_tensors[i]) api->ReleaseValue(output_tensors[i]);
    for (int i=0; i<4; ++i) if (input_tensors[i]) api->ReleaseValue(input_tensors[i]);
    if (mem_info) api->ReleaseMemoryInfo(mem_info);
    return 1;
}

/**
 * @brief Initialize GTCRN context
 *
 * @param gtcrn       The GTCRN context
 * @param model_path  Path to trained GTCRN model (.onnx format)
 */
GTCRN* gtcrn_init(const char *model_path) {
    GTCRN* gtcrn = calloc(1, sizeof(GTCRN));
    if (!gtcrn) return NULL;

    // should be public
    const OrtApi* api = OrtGetApiBase()->GetApi(ORT_API_VERSION);

    api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "GTCRN Processor", &gtcrn->env);
    api->CreateSessionOptions(&gtcrn->session_options);
    api->SetIntraOpNumThreads(gtcrn->session_options, 1);
    api->SetSessionGraphOptimizationLevel(gtcrn->session_options, ORT_ENABLE_EXTENDED);

    if (api->CreateSession(gtcrn->env, model_path, gtcrn->session_options, &gtcrn->session)) {
        fprintf(stderr, "[-] Failed to load ONNX model '%s'\n", model_path);
        goto fail;
    }

    gtcrn->conv_cache  = calloc(CONV_CACHE_SHAPE,  sizeof(float));
    gtcrn->tra_cache   = calloc(TRA_CACHE_SHAPE,   sizeof(float));
    gtcrn->inter_cache = calloc(INTER_CACHE_SHAPE, sizeof(float));
    gtcrn->window      = malloc(sizeof(float)*WINDOW_SIZE);
    init_sqrt_hann_window(gtcrn->window, WINDOW_SIZE);

    gtcrn->fft_input         = fftwf_alloc_real(N_FFT);
    gtcrn->fft_output        = fftwf_alloc_complex(N_FFT/2 + 1);
    gtcrn->ifft_input        = fftwf_alloc_complex(N_FFT/2 + 1);
    gtcrn->ifft_output       = fftwf_alloc_real(N_FFT);

    gtcrn->fft_plan          = fftwf_plan_dft_r2c_1d(N_FFT, gtcrn->fft_input, gtcrn->fft_output, FFTW_ESTIMATE);
    gtcrn->ifft_plan         = fftwf_plan_dft_c2r_1d(N_FFT, gtcrn->ifft_input, gtcrn->ifft_output, FFTW_ESTIMATE);

    /* these property members are utilised for online streaming used for buffer accumulation */
    gtcrn->input_buffer      = calloc(WINDOW_SIZE*2, sizeof(float));
    gtcrn->output_buffer     = calloc(WINDOW_SIZE*2, sizeof(float));
    gtcrn->samples_in_buffer = 0;
    gtcrn->samples_output    = 0;

    return gtcrn;

fail:
    gtcrn_free(gtcrn);
    return NULL;
}

/**
 * @brief Process the audio to obtain clean audio
 *
 * @param gtcrn         The GTCRN context
 * @param input_audio   Chunk of audio data for STFT
 * @param input_len     Length of input audio buffer
 * @param output_audio  Output audio buffer (should be allocated by caller)
 * @return              Number of samples processed/output
 */
size_t gtcrn_process(GTCRN *gtcrn, const float *input_audio, size_t input_len, float *output_audio) {
    /* TODO: While this process is still valid, there can be some fade-in/out artifacts which can
    obstruct the speech audio. What can be considered is to pad the input WINDOW_SIZE/2 on both
    sides of the STFT window as well as applying the windowing once on STFT. Also a per-sample
    denominator for amplitude preservation. */
    float* buffer = malloc(sizeof(float)*(input_len+WINDOW_SIZE)); /* should be calloc */
    memcpy(buffer, input_audio, input_len*sizeof(float));

    size_t output_index = 0;
    size_t i=0;
    while(i < input_len) {
        float chunk[WINDOW_SIZE] = {0};
        size_t chunk_size = (input_len-i) < WINDOW_SIZE ? (input_len-i) : WINDOW_SIZE;
        memcpy(chunk, &buffer[i], sizeof(float)*chunk_size); /* NOTE: unnecessary use of memcpy and allocation of chunk buffer */

        /* apply window and perform FFT */
        for(size_t j=0; j<WINDOW_SIZE; ++j)
            gtcrn->fft_input[j] = chunk[j] * gtcrn->window[j];
        fftwf_execute(gtcrn->fft_plan);

        /* prepare input data for gtcrn model: (1, 257, 1, 2) */
        float input_data[MIX_SHAPE] = {0};
        for(size_t k=0; k < N_FFT/2+1; ++k) {
            input_data[k*2]     = gtcrn->fft_output[k][0];
            input_data[k*2 + 1] = gtcrn->fft_output[k][1];
        }

        /* inference step */
        float enh[MIX_SHAPE] = {0};
        gtcrn_run_inference(gtcrn, input_data, gtcrn->conv_cache, gtcrn->tra_cache, gtcrn->inter_cache, enh);

        /* extract enhanced spectrum */
        for(size_t k=0;k<N_FFT/2+1;++k) {
            gtcrn->ifft_input[k][0] = enh[k*2];
            gtcrn->ifft_input[k][1] = enh[k*2+1];
        }
        fftwf_execute(gtcrn->ifft_plan);

        /* apply window and overlap-add */
        for(size_t j=0; j<WINDOW_SIZE; ++j) {
            float s = gtcrn->ifft_output[j] / N_FFT * gtcrn->window[j];
            if(output_index + j < input_len)
                output_audio[output_index+j] += s;
        }
        output_index += HOP_SIZE;
        i += HOP_SIZE;
    }

    free(buffer);
    return input_len;
}

/**
 * @brief Process the audio to obtain clean audio real-time
 *
 * @param gtcrn        The GTCRN context
 * @param input_chunk  Chunk of audio data for STFT
 * @param chunk_size   Size of the input chunk
 * @param output_chunk Buffer to store output samples
 * @param output_size  Pointer to store the number of output samples produced
 */
void gtcrn_process_streaming(GTCRN *gtcrn, const float *input_chunk, size_t chunk_size, 
    float *output_chunk, size_t *output_size) {
    if (!gtcrn || !input_chunk || !output_chunk || !output_size) {
        if (output_size) *output_size = 0;
        return;
    }

    *output_size = 0;
    size_t output_idx = 0;

    /* add input chunk to internal buffer */
    for (size_t i = 0; i < chunk_size; ++i) {
        gtcrn->input_buffer[gtcrn->samples_in_buffer % (WINDOW_SIZE * 2)] = input_chunk[i];
        gtcrn->samples_in_buffer++;

        /* process if we have enough samples for a frame */
        if (gtcrn->samples_in_buffer >= WINDOW_SIZE &&
            (gtcrn->samples_in_buffer - WINDOW_SIZE) % HOP_SIZE == 0) {

            /* extract current frame */
            float frame[WINDOW_SIZE];
            int start_idx = (gtcrn->samples_in_buffer - WINDOW_SIZE) % (WINDOW_SIZE * 2);

            for (int j = 0; j < WINDOW_SIZE; ++j) {
                frame[j] = gtcrn->input_buffer[(start_idx + j) % (WINDOW_SIZE * 2)];
            }

            /* apply window and perform FFT */
            for (int j = 0; j < WINDOW_SIZE; ++j) {
                gtcrn->fft_input[j] = frame[j] * gtcrn->window[j];
            }
            fftwf_execute(gtcrn->fft_plan);

            /* prepare input data for gtcrn model: (1, 257, 1, 2) */
            float input_data[MIX_SHAPE] = {0};
            for (int k = 0; k < N_FFT / 2 + 1; ++k) {
                input_data[k * 2] = gtcrn->fft_output[k][0];     /* real */
                input_data[k * 2 + 1] = gtcrn->fft_output[k][1]; /* imaginary */
            }

            /* inference step */
            float enh[MIX_SHAPE] = {0};
            if (gtcrn_run_inference(gtcrn, input_data, gtcrn->conv_cache,
                                   gtcrn->tra_cache, gtcrn->inter_cache, enh) != 0) {
                /* continue with next frame if inference fails (might change this) */
                continue;
            }

            /* extract enhanced spectrum from IFFT */
            for (int k = 0; k < N_FFT / 2 + 1; ++k) {
                gtcrn->ifft_input[k][0] = enh[k * 2];     /* real */
                gtcrn->ifft_input[k][1] = enh[k * 2 + 1]; /* imaginary */
            }
            fftwf_execute(gtcrn->ifft_plan);

            /* append to output buffer with proper overlap-add */
            int output_start = gtcrn->samples_output % (WINDOW_SIZE * 2);
            for (int j = 0; j < WINDOW_SIZE; ++j) {
                float time_sample = gtcrn->ifft_output[j] / N_FFT * gtcrn->window[j];
                gtcrn->output_buffer[(output_start + j) % (WINDOW_SIZE * 2)] += time_sample;
            }

            /* output HOP_SIZE samples */
            for (int j = 0; j < HOP_SIZE; ++j) {
                int idx = (gtcrn->samples_output + j) % (WINDOW_SIZE * 2);
                output_chunk[output_idx++] = gtcrn->output_buffer[idx];
                /* clear buffer after reading */
                gtcrn->output_buffer[idx] = 0.0f;
            }

            gtcrn->samples_output += HOP_SIZE;
            *output_size += HOP_SIZE;
        }
    }
}

/**
 * @brief Reset the buffer data from streaming state
 *
 * @param gtcrn  The GTCRN context
 */
void gtcrn_reset_streaming_state(GTCRN *gtcrn) {
    if (!gtcrn) return;

    memset(gtcrn->input_buffer, 0, sizeof(float) * WINDOW_SIZE * 2);
    memset(gtcrn->output_buffer, 0, sizeof(float) * WINDOW_SIZE * 2);
    gtcrn->samples_in_buffer = 0;
    gtcrn->samples_output = 0;

    /* Optionally reset the model cache states for a clean start. Uncomment these lines to reset the model's internal state */
    /*
    memset(gtcrn->conv_cache, 0, sizeof(float) * CONV_CACHE_SHAPE);
    memset(gtcrn->tra_cache, 0, sizeof(float) * TRA_CACHE_SHAPE);
    memset(gtcrn->inter_cache, 0, sizeof(float) * INTER_CACHE_SHAPE);
    */
}

/**
 * @brief Print to stdout associated model's metadata
 * This includes: inputs, outputs, in shape and out shape
 *
 * @param gtcrn  The GTCRN context
 */
void gtcrn_print_model_metadata(GTCRN *gtcrn) {
    /* should be public */
    const OrtApi* api = OrtGetApiBase()->GetApi(ORT_API_VERSION);

    OrtAllocator* allocator;
    api->GetAllocatorWithDefaultOptions(&allocator);

    size_t num_inputs = 0, num_outputs = 0;

    api->SessionGetInputCount(gtcrn->session, &num_inputs);
    printf("Found %zu input(s)\n", num_inputs);
    for(size_t i = 0; i < num_inputs; ++i) {
        char* name;
        api->SessionGetInputName(gtcrn->session, i, allocator, &name);
        printf("Input %zu: %s\n", i, name);
        api->AllocatorFree(allocator, name);
    }

    api->SessionGetOutputCount(gtcrn->session, &num_outputs);
    printf("Found %zu output(s)\n", num_outputs);
    for(size_t i = 0; i < num_outputs; ++i) {
        char* name;
        api->SessionGetOutputName(gtcrn->session, i, allocator, &name);
        printf("Output %zu: %s\n", i, name);
        api->AllocatorFree(allocator, name);
    }
}

/**
 * @brief Free GTCRN context
 *
 * @param gtcrn  The GTCRN context
 */
void gtcrn_free(GTCRN *gtcrn) {
    if (!gtcrn) return;

    /* should be public */
    const OrtApi* api = OrtGetApiBase()->GetApi(ORT_API_VERSION);

    if(gtcrn->fft_plan)        fftwf_destroy_plan(gtcrn->fft_plan);
    if(gtcrn->ifft_plan)       fftwf_destroy_plan(gtcrn->ifft_plan);
    if(gtcrn->fft_input)       fftwf_free(gtcrn->fft_input);
    if(gtcrn->fft_output)      fftwf_free(gtcrn->fft_output);
    if(gtcrn->ifft_input)      fftwf_free(gtcrn->ifft_input);
    if(gtcrn->ifft_output)     fftwf_free(gtcrn->ifft_output);

    if(gtcrn->window)          free(gtcrn->window);

    if(gtcrn->conv_cache)      free(gtcrn->conv_cache);
    if(gtcrn->tra_cache)       free(gtcrn->tra_cache);
    if(gtcrn->inter_cache)     free(gtcrn->inter_cache);
    if(gtcrn->input_buffer)    free(gtcrn->input_buffer);
    if(gtcrn->output_buffer)   free(gtcrn->output_buffer);

    if(gtcrn->session)         api->ReleaseSession(gtcrn->session);
    if(gtcrn->session_options) api->ReleaseSessionOptions(gtcrn->session_options);
    if(gtcrn->env)             api->ReleaseEnv(gtcrn->env);

    free(gtcrn);
}

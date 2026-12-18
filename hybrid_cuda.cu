#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <mpi.h>
#include <cuda_runtime.h>

__host__ __device__
static bool inD(double x, double y) {
    return (fabs(x) + fabs(y) < 2.0) && (y < 1.0);
}
__host__ __device__
static double v0(double x, double y) {
    return sin(x + y);
}

__global__ void init_kernel(double* Q, double* F, double* w, double* D,
                            int Mloc, int Nloc, int nx,
                            int istart, int jstart,
                            double h1, double h2, double eps2,
                            double A1, double A2,
                            int my_px, int p_x, int my_py, int p_y,
                            int Mg, int Ng)
{
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 0 || i > Mloc + 1 || j < 0 || j > Nloc + 1) return;

    int gi = istart + i;
    int gj = jstart + j;
    int k = i * nx + j;

    bool isGamma = (gi == 0 || gi == Mg + 1 || gj == 0 || gj == Ng + 1);
    if (isGamma) {
        w[k] = v0(A1 + gi * h1, A2 + gj * h2);
        Q[k] = 0.0;
        F[k] = 0.0;
        D[k] = 1.0;
        return;
    }

    if (i < 1 || i > Mloc || j < 1 || j > Nloc) {
        w[k] = 0.0;
        Q[k] = 0.0;
        F[k] = 0.0;
        D[k] = 1.0;
        return;
    }

    double x = A1 + gi * h1;
    double y = A2 + gj * h2;
    double q, f;
    if (inD(x, y)) { q = 0.0; f = 1.0; }
    else           { q = 1.0 / eps2; f = 0.0; }
    Q[k] = q;
    F[k] = f;
    w[k] = v0(x, y);
    D[k] = 2.0 / (h1 * h1) + 2.0 / (h2 * h2) + q;
}

__global__ void matvec_kernel(const double* in, double* out, const double* Q,
                              int Mloc, int Nloc, int nx,
                              double ih1, double ih2)
{
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 1 || i > Mloc || j < 1 || j > Nloc) return;
    int k = i * nx + j;
    out[k] = (2.0 * ih1 + 2.0 * ih2 + Q[k]) * in[k]
           - ih1 * in[k + nx] - ih1 * in[k - nx]
           - ih2 * in[k + 1]  - ih2 * in[k - 1];
}

__global__ void dot_kernel(const double* a, const double* b,
                           int Mloc, int Nloc, int nx,
                           double* partial)
{
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    double s = 0.0;
    if (i >= 1 && i <= Mloc && j >= 1 && j <= Nloc) {
        int k = i * nx + j;
        s = a[k] * b[k];
    }
    if (s != 0.0) atomicAdd(partial, s);
}

__global__ void update_kernel(double* w, double* r, double* z,
                              const double* p, const double* Ap, const double* D,
                              int Mloc, int Nloc, int nx,
                              double alpha, double* dl_partial)
{
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 1 || i > Mloc || j < 1 || j > Nloc) return;
    int k = i * nx + j;
    double d = alpha * p[k];
    w[k] += d;
    r[k] -= alpha * Ap[k];
    z[k] = r[k] / D[k];
    atomicAdd(dl_partial, d * d);
}

__global__ void update_p_kernel(double* p, const double* z,
                                int Mloc, int Nloc, int nx, double beta)
{
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 1 || i > Mloc || j < 1 || j > Nloc) return;
    int k = i * nx + j;
    p[k] = z[k] + beta * p[k];
}

static void exchange_halos(double* dev, int Mloc, int Nloc, int nx,
                           int left, int right, int top, int bottom)
{
    double* h = (double*)malloc((size_t)(Mloc + 2) * nx * sizeof(double));
    cudaMemcpy(h, dev, (size_t)(Mloc + 2) * nx * sizeof(double), cudaMemcpyDeviceToHost);

    if (left != MPI_PROC_NULL)
        MPI_Sendrecv(&h[1 * nx + 1], Nloc, MPI_DOUBLE, left, 0,
                     &h[1 * nx + Nloc + 1], Nloc, MPI_DOUBLE, right, 0,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    if (right != MPI_PROC_NULL)
        MPI_Sendrecv(&h[Mloc * nx + 1], Nloc, MPI_DOUBLE, right, 1,
                     &h[0 * nx + 1], Nloc, MPI_DOUBLE, left, 1,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);

    if (top != MPI_PROC_NULL) {
        double* sb = (double*)malloc(Mloc * sizeof(double));
        double* rb = (double*)malloc(Mloc * sizeof(double));
        for (int i = 1; i <= Mloc; i++) sb[i-1] = h[i * nx + 1];
        MPI_Sendrecv(sb, Mloc, MPI_DOUBLE, top, 2,
                     rb, Mloc, MPI_DOUBLE, bottom, 2,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        for (int i = 1; i <= Mloc; i++) h[i * nx + Nloc + 1] = rb[i-1];
        free(sb); free(rb);
    }
    if (bottom != MPI_PROC_NULL) {
        double* sb = (double*)malloc(Mloc * sizeof(double));
        double* rb = (double*)malloc(Mloc * sizeof(double));
        for (int i = 1; i <= Mloc; i++) sb[i-1] = h[i * nx + Nloc];
        MPI_Sendrecv(sb, Mloc, MPI_DOUBLE, bottom, 3,
                     rb, Mloc, MPI_DOUBLE, top, 3,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        for (int i = 1; i <= Mloc; i++) h[i * nx + 0] = rb[i-1];
        free(sb); free(rb);
    }

    cudaMemcpy(dev, h, (size_t)(Mloc + 2) * nx * sizeof(double), cudaMemcpyHostToDevice);
    free(h);
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int Mg = (argc > 1 ? atoi(argv[1]) : 80);
    int Ng = (argc > 2 ? atoi(argv[2]) : 80);
    const double A1 = -2.0, B1 = 2.0, A2 = -2.0, B2 = 2.0;
    double h1 = (B1 - A1) / Mg;
    double h2 = (B2 - A2) / Ng;
    double h = fmax(h1, h2);
    double eps = h * h;
    double eps2 = eps * eps;
    double ih1 = 1.0 / (h1 * h1);
    double ih2 = 1.0 / (h2 * h2);

    int p_x = (int)(sqrt((double)size) + 0.5);
    while (size % p_x != 0) p_x--;
    int p_y = size / p_x;
    int my_px = rank % p_x;
    int my_py = rank / p_x;

    int baseM = Mg / p_x, remM = Mg % p_x;
    int Mloc = baseM + (my_px < remM ? 1 : 0);
    int istart = baseM * my_px + (my_px < remM ? my_px : remM);

    int baseN = Ng / p_y, remN = Ng % p_y;
    int Nloc = baseN + (my_py < remN ? 1 : 0);
    int jstart = baseN * my_py + (my_py < remN ? my_py : remN);

    int nx = Nloc + 2;
    int lsize = (Mloc + 2) * nx;

    double *dQ, *dF, *dw, *dD, *dr, *dz, *dp, *dAp;
    cudaMalloc(&dQ, lsize * sizeof(double));
    cudaMalloc(&dF, lsize * sizeof(double));
    cudaMalloc(&dw, lsize * sizeof(double));
    cudaMalloc(&dD, lsize * sizeof(double));
    cudaMalloc(&dr, lsize * sizeof(double));
    cudaMalloc(&dz, lsize * sizeof(double));
    cudaMalloc(&dp, lsize * sizeof(double));
    cudaMalloc(&dAp, lsize * sizeof(double));

    dim3 block(16, 16);
    dim3 grid((Nloc + 2 + 15) / 16, (Mloc + 2 + 15) / 16);

    init_kernel<<<grid, block>>>(dQ, dF, dw, dD, Mloc, Nloc, nx,
                                 istart, jstart, h1, h2, eps2, A1, A2,
                                 my_px, p_x, my_py, p_y, Mg, Ng);
    cudaDeviceSynchronize();

    int left   = (my_px == 0) ? MPI_PROC_NULL : rank - 1;
    int right  = (my_px == p_x - 1) ? MPI_PROC_NULL : rank + 1;
    int top    = (my_py == 0) ? MPI_PROC_NULL : rank - p_x;
    int bottom = (my_py == p_y - 1) ? MPI_PROC_NULL : rank + p_x;

    double* hQ = (double*)malloc(lsize * sizeof(double));
    double* hF = (double*)malloc(lsize * sizeof(double));
    double* hD = (double*)malloc(lsize * sizeof(double));
    double* hw = (double*)malloc(lsize * sizeof(double));
    double* hAp = (double*)malloc(lsize * sizeof(double));
    cudaMemcpy(hQ, dQ, lsize * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(hF, dF, lsize * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(hD, dD, lsize * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(hw, dw, lsize * sizeof(double), cudaMemcpyDeviceToHost);

    exchange_halos(dw, Mloc, Nloc, nx, left, right, top, bottom);
    matvec_kernel<<<grid, block>>>(dw, dAp, dQ, Mloc, Nloc, nx, ih1, ih2);
    cudaDeviceSynchronize();
    cudaMemcpy(hAp, dAp, lsize * sizeof(double), cudaMemcpyDeviceToHost);

    double* hr = (double*)malloc(lsize * sizeof(double));
    double* hz = (double*)malloc(lsize * sizeof(double));
    for (int i = 1; i <= Mloc; i++) {
        for (int j = 1; j <= Nloc; j++) {
            int k = i * nx + j;
            int gi = istart + i, gj = jstart + j;
            double B_val = hF[k] + hQ[k] * v0(A1 + gi * h1, A2 + gj * h2);
            hr[k] = B_val - hAp[k];
            hz[k] = hr[k] / hD[k];
        }
    }
    cudaMemcpy(dr, hr, lsize * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(dz, hz, lsize * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(dp, hz, lsize * sizeof(double), cudaMemcpyHostToDevice);

    double *d_partial;
    cudaMalloc(&d_partial, sizeof(double));

    cudaMemset(d_partial, 0, sizeof(double));
    dot_kernel<<<grid, block>>>(dz, dr, Mloc, Nloc, nx, d_partial);
    cudaDeviceSynchronize();
    double loc = 0.0;
    cudaMemcpy(&loc, d_partial, sizeof(double), cudaMemcpyDeviceToHost);
    double gzr = 0.0;
    MPI_Allreduce(&loc, &gzr, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    double z_r = gzr * h1 * h2;

    int iter = 0, maxit = Mg * Ng;
    double delta = 1e-7;

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    float ms_total = 0.0f;

    cudaEventRecord(ev0);
    while (iter < maxit) {
        iter++;
        exchange_halos(dp, Mloc, Nloc, nx, left, right, top, bottom);
        matvec_kernel<<<grid, block>>>(dp, dAp, dQ, Mloc, Nloc, nx, ih1, ih2);
        cudaDeviceSynchronize();

        cudaMemset(d_partial, 0, sizeof(double));
        dot_kernel<<<grid, block>>>(dAp, dp, Mloc, Nloc, nx, d_partial);
        cudaDeviceSynchronize();
        double app_l = 0.0;
        cudaMemcpy(&app_l, d_partial, sizeof(double), cudaMemcpyDeviceToHost);
        double app_g = 0.0;
        MPI_Allreduce(&app_l, &app_g, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        double app = app_g * h1 * h2;

        double alpha = z_r / app;

        cudaMemset(d_partial, 0, sizeof(double));
        update_kernel<<<grid, block>>>(dw, dr, dz, dp, dAp, dD,
                                       Mloc, Nloc, nx, alpha, d_partial);
        cudaDeviceSynchronize();
        double dl_l = 0.0;
        cudaMemcpy(&dl_l, d_partial, sizeof(double), cudaMemcpyDeviceToHost);
        double dl_g = 0.0;
        MPI_Allreduce(&dl_l, &dl_g, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        double diff = sqrt(dl_g * h1 * h2);

        cudaMemset(d_partial, 0, sizeof(double));
        dot_kernel<<<grid, block>>>(dz, dr, Mloc, Nloc, nx, d_partial);
        cudaDeviceSynchronize();
        double zr_l = 0.0;
        cudaMemcpy(&zr_l, d_partial, sizeof(double), cudaMemcpyDeviceToHost);
        double zr_g = 0.0;
        MPI_Allreduce(&zr_l, &zr_g, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        double zr_new = zr_g * h1 * h2;

        if (diff < delta) { z_r = zr_new; break; }

        double beta = zr_new / z_r;
        z_r = zr_new;
        update_p_kernel<<<grid, block>>>(dp, dz, Mloc, Nloc, nx, beta);
        cudaDeviceSynchronize();
    }
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    cudaEventElapsedTime(&ms_total, ev0, ev1);

    if (rank == 0) {
        printf("Step C: MPI=%d Grid=%dx%d iters=%d time=%.4f s (kernel %.2f ms)\n",
               size, Mg, Ng, iter, ms_total / 1000.0, ms_total);
    }

    cudaMemcpy(hw, dw, lsize * sizeof(double), cudaMemcpyDeviceToHost);

    int gi_c = Mg / 2, gj_c = Ng / 4;
    if (gi_c >= istart && gi_c < istart + Mloc && gj_c >= jstart && gj_c < jstart + Nloc) {
        int li = gi_c - istart, lj = gj_c - jstart;
        printf("rank %d: w(%d,%d) = %.6f\n", rank, gi_c, gj_c, hw[li * nx + lj]);
    }

    int gi_c2 = Mg / 2, gj_c2 = 3 * Ng / 4;
    if (gi_c2 >= istart && gi_c2 < istart + Mloc && gj_c2 >= jstart && gj_c2 < jstart + Nloc) {
        int li = gi_c2 - istart, lj = gj_c2 - jstart;
        printf("rank %d: w(%d,%d) = %.6f\n", rank, gi_c2, gj_c2, hw[li * nx + lj]);
    }

    free(hQ); free(hF); free(hD); free(hw); free(hAp); free(hr); free(hz);
    cudaFree(dQ); cudaFree(dF); cudaFree(dw); cudaFree(dD);
    cudaFree(dr); cudaFree(dz); cudaFree(dp); cudaFree(dAp); cudaFree(d_partial);

    MPI_Finalize();
    return 0;
}
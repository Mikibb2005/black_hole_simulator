#include <stdio.h>
#include <stdint.h>
#include <math.h>
#include <stdlib.h>
#include <omp.h>



// ======== LA ESTRUCTuRa DE DATOS DEL RAYO ========

typedef struct
{
    double r_s; //radio schworzschild --> r_s = 2GM/c² (= 2)
    double r_isco; //radio de la orbita estable --> r_isco = 3*r_s = 6
    double r_max; //radio de escape (dependiendo de la simulacion)
    double r_disk_int; //radio interior del disco de acrecion del blackhole
    double r_disk_ext; //radio exterior del disco de acrecion del blackhole
} blackhole;

typedef struct
{
    double r;
    double theta; //θ
    double phi;    // φ
    double dr; //   dr/dλ --> vel. radial
    double dtheta; // dθ/dλ --> vel. polar
    double dphi; // dφ/dλ --> vel. angluar
} raystate;

typedef struct
{
    raystate state; //estado momentaneo de cada rayo
    double L; // momento angular
    double E; //energia
    int steps; // pasos dados (detectar rayos)
} ray;


// ======== LA ESTRUCTuRa DE DATOS DE LA INTEGRACION ========

typedef enum
{
    CAIDO,
    EN_DISCO_ACRECION,
    ESCAPADO,
    ENCERRADO    
}rayout ;

typedef struct
{
    rayout estado;
    double r_disk;
    double phi_disk;
    double theta_escape;
    double phi_escape;
}rayres;


typedef struct
{
    double pos[3];
    double vista[3];
    double arriba[3];
    double derecha[3];
    double fov;
}camara;


typedef struct
{
    uint8_t r, g, b; // 0 - 255
}pixel;


typedef struct 
{
    int width;
    int height;
    pixel *data;        // Array plano: data[y * width + x]
} framebuffer;

typedef struct 
{
    int width;
    int height;
    pixel *data;
} textura;

typedef struct 
{
    double step;        // Paso inicial dλ
    double step_min;    // Paso mínimo (para paso adaptativo)
    double step_max;    // Paso máximo
    int max_steps;      // Límite de iteraciones por rayo
    int adaptive;       // Flag: 0 = paso fijo, 1 = paso adaptativo
} integrator_config;

void normalizar_vector3(double v[3])
{
    double m = sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
    if (m < 1e-12) return;
    for (int i = 0; i < 3; i++)
    {
        v[i] /= m;
    }
}

void prod_cruz_vec3(double a[3], double b[3], double out[3])
{
    out[0] = (a[1]*b[2]) - (a[2]*b[1]);
    out[1] = (a[2]*b[0]) - (a[0]*b[2]);
    out[2] = (a[0]*b[1]) - (a[1]*b[0]);    
}

double prod_punto(double a[3], double b[3])
{
    return (a[0]*b[0]) + (a[1]*b[1]) + (a[2]*b[2]);
}

void init_camara(camara *c)
{
    normalizar_vector3(c->vista);
    normalizar_vector3(c->arriba);
    
    prod_cruz_vec3(c->vista, c->arriba, c->derecha);

    normalizar_vector3(c->derecha);
}

void pixel_a_3D(const camara *c, int i, int j, int width, int height, double dir[3])
{
    double u = ((i + 0.5)/width) * 2.0 - 1.0;
    double v = ((j + 0.5) / height) * 2.0 - 1.0;
    v = -v;

    double aspecto = (double)width/height;
    u *= aspecto;

    double escala = tan(c->fov/2.0);
    u *= escala;
    v *= escala;

    for(int k = 0; k < 3; k++)
    {
        dir[k] = c->vista[k] + u * c->derecha[k] + v * c->arriba[k];
    }

    normalizar_vector3(dir);
}

void cartesiana_a_esferica(const double pos[3], const double dir[3], raystate *s)
{
    double x = pos[0], y = pos[1], z = pos[2];
    double dx = dir[0], dy = dir[1], dz = dir[2];

    double rho = sqrt(x*x + y*y);

    s->r = sqrt(x*x + y*y + z*z);
    s->theta = acos(z / s->r);
    s->phi = atan2(y, x);

    s->dr = (x*dx + y*dy + z*dz) / s->r;

    if (rho < 1e-12) 
    {
        s->dtheta = 0.0;
        s->dphi = 0.0;
    } 
    else 
    {
        s->dtheta = ((z / s->r) * (x*dx + y*dy) - rho * dz) / (s->r * rho);
        s->dphi = (x*dy - y*dx) / (rho * rho);
    }
}

void calcular_L_E(const raystate *s, const blackhole *bh, double *E, double *L)
{
    double f = 1.0 - bh->r_s / s->r;
    double sin_t = sin(s->theta);
    double sin2 = sin_t * sin_t;
    double r2 = s->r * s->r;

    *L = r2 * sin_t * s->dphi;
    *E = sqrt(f * (f + s->dr * s->dr + r2 * s->dtheta * s->dtheta + r2 * sin2 * s->dphi * s->dphi));
}

ray construir_rayo(const camara *cam, double dir[3], const blackhole *bh)
{
    ray rayo;
    cartesiana_a_esferica(cam->pos, dir, &rayo.state);
    calcular_L_E(&rayo.state, bh, &rayo.E, &rayo.L);
    rayo.steps = 0;
    return rayo;
}

void derivadas(double s[6], double E, const blackhole *bh, double out[6])
{
    double r = s[0];
    double theta = s[1];
    double dr = s[3];
    double dtheta = s[4];
    double dphi = s[5];

    double f = 1.0 - bh->r_s / r;
    double sinT = sin(theta);
    double cosT = cos(theta);

    out[0] = dr;
    out[1] = dtheta;
    out[2] = dphi;

    out[3] = - (bh->r_s * E*E) / (2*r*r * f) + (bh->r_s) / (2*r*r * f) * dr*dr + r*f * dtheta*dtheta + r*f * sinT*sinT * dphi*dphi;

    out[4] = -(2.0/r) * dr * dtheta + sinT * cosT * dphi*dphi;

    //out[5] = -(2.0/r) * dr * dphi - 2.0 * (cosT/sinT) * dtheta * dphi;

    if (fabs(sinT) < 1e-10)
    {
        out[5] = -(2.0/r) * dr * dphi;
    }
    else
    {
        out[5] = -(2.0/r) * dr * dphi - 2.0 * (cosT/sinT) * dtheta * dphi;
    }
}

void rk4_paso(double s[6], double E, const blackhole *bh, double h)
{
    double k1[6], k2[6], k3[6], k4[6];
    double tmp[6];

    // k1 = derivadas en s
    derivadas(s, E, bh, k1);

    // k2 = derivadas en s + h/2 * k1
    for (int i = 0; i < 6; i++) 
    {
        tmp[i] = s[i] + 0.5*h * k1[i];
    }
    derivadas(tmp, E, bh, k2);

    // k3 = derivadas en s + h/2 * k2
    for (int i = 0; i < 6; i++) 
    {
        tmp[i] = s[i] + 0.5*h * k2[i];
    }
    derivadas(tmp, E, bh, k3);

    // k4 = derivadas en s + h * k3
    for (int i = 0; i < 6; i++) 
    {
        tmp[i] = s[i] + h * k3[i];
    }
    derivadas(tmp, E, bh, k4);

    // Combinar: s += h/6 * (k1 + 2k2 + 2k3 + k4)
    for (int i = 0; i < 6; i++)
    {
        s[i] += (h/6.0) * (k1[i] + 2*k2[i] + 2*k3[i] + k4[i]);
    }
}

rayres integrar_rayo(ray *rayo, const blackhole *bh, const integrator_config *cfg)
{
    // Empaquetar raystate en array plano para RK4
    double s[6] = {
        rayo->state.r,
        rayo->state.theta,
        rayo->state.phi,
        rayo->state.dr,
        rayo->state.dtheta,
        rayo->state.dphi
    };

    double theta_prev = s[1];

    for (int step = 0; step < cfg->max_steps; step++)
    {
        rk4_paso(s, rayo->E, bh, cfg->step);
        rayo->steps++;

        double r = s[0];

        // Cae al horizonte
        if (r < bh->r_s * 1.01) 
        {
            return (rayres){ .estado = CAIDO };
        }

        // Escape
        if (r > bh->r_max) 
        {
            return (rayres){ .estado = ESCAPADO, .theta_escape = s[1], .phi_escape   = s[2] };
        }

        // cruza el disco
        double theta_actual = s[1];
        if ((theta_prev - M_PI_2) * (theta_actual - M_PI_2) < 0) 
        {
            if (r >= bh->r_disk_int && r <= bh->r_disk_ext) 
            {
                return (rayres){ .estado   = EN_DISCO_ACRECION, .r_disk   = r, .phi_disk = s[2] };
            }
        }
        theta_prev = theta_actual;
    }

    return (rayres){ .estado = ENCERRADO };
}


pixel color_segun_resultado(const rayres *res)
{
    switch (res->estado)
    {
        case CAIDO:
            return (pixel){40, 40, 40};
        case ENCERRADO:
            return (pixel){40, 40, 40};
        case EN_DISCO_ACRECION:
        {
            double t = (res->r_disk - 6.0) / (20.0 - 6.0);
            t = 1.0 - t;
            uint8_t v = (uint8_t)(t * 255);
            return (pixel){v, v, v};
        }

        case ESCAPADO:
        {
            return (pixel){0, 0, 0};
        }
    }
    return (pixel){255, 0, 255};
}

void guardar_ppm(const framebuffer *fb, const char *nombre)
{
    FILE *f = fopen(nombre, "wb");
    if (!f) return;

    fprintf(f, "P6\n%d %d\n255\n", fb->width, fb->height);

    for (int i = 0; i < fb->width * fb->height; i++)
    {
        fputc(fb->data[i].r, f);
        fputc(fb->data[i].g, f);
        fputc(fb->data[i].b, f);
    }

    fclose(f);
}

int main()
{
    //inicializar bh, config del integrador, camara, framebuffer
    blackhole bh = { .r_s = 2.0, .r_isco = 6.0, .r_max = 50.0, .r_disk_int = 6.0, .r_disk_ext = 20.0};
    integrator_config cfg = {.step = 0.05, .step_min = 0.001, .step_max = 0.1, .max_steps = 10000, .adaptive = 0};
    camara cam = {.pos = {0, 20, 0}, .vista = {0, -1, 0}, .fov = M_PI / 2.0, .arriba = {0,0,1}};
    framebuffer fb = {.width = 800, .height = 600, .data = malloc(800*600*sizeof(pixel))};

    //inicializar camara
    init_camara(&cam);
    printf("camara incializada");

    //dibujar rayos por cada pixel del fb
    #pragma omp parallel for //collapse(2)
    for(int j = 0; j < fb.height; j++)
    {
        for(int i = 0; i < fb.width; i++)
        {
            double dir[3];
            pixel_a_3D(&cam, i, j, fb.width, fb.height, dir);

            ray r = construir_rayo(&cam, dir, &bh);

            rayres res = integrar_rayo(&r, &bh, &cfg);

            fb.data[j * fb.width + i] = color_segun_resultado(&res);
            //printf("pixel ready %d , %d\n", i, j);
        }
        printf("linea ready %d\n", j);
    }

    guardar_ppm(&fb, "output.ppm");
    free(fb.data);
    printf("TODO PERFE\n");
    return 0;
}
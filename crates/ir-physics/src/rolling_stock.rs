use crate::resistance::ResistanceModel;

/// Tractive effort curve parameterized by starting TE and continuous rail power.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TractiveEffortCurve {
    /// Starting / maximum tractive effort in Newtons.
    pub max_te_n: f64,
    /// Continuous traction power at the rail in Watts.
    pub continuous_power_w: f64,
    /// Optional acceleration cap in m/s² (e.g. 0.8 m/s² for Vande Bharat EMU).
    pub max_accel_m_s2: Option<f64>,
}

impl TractiveEffortCurve {
    /// Available tractive effort in Newtons at speed `v_m_s` (m/s).
    #[inline]
    pub fn tractive_effort_n(&self, v_m_s: f64) -> f64 {
        let v = v_m_s.max(0.0);
        if v < 1e-3 {
            self.max_te_n
        } else {
            self.max_te_n.min(self.continuous_power_w / v)
        }
    }
}

/// Complete physical specification of an Indian Railways train consist.
#[derive(Debug, Clone, PartialEq)]
pub struct TrainConsist {
    pub name: String,
    /// Total consist length in meters.
    pub length_m: f64,
    /// Locomotive / powered mass in metric tonnes.
    pub loco_mass_t: f64,
    /// Trailing (coach / wagon) mass in metric tonnes.
    pub trailing_mass_t: f64,
    /// Rotational inertia factor (>= 1.0; e.g. 1.06 for passenger/EMU, 1.0 for point-mass tests).
    pub rotational_mass_factor: f64,
    /// Maximum permissible consist speed in m/s.
    pub max_speed_m_s: f64,
    /// Tractive effort curve.
    pub traction: TractiveEffortCurve,
    /// Rolling resistance model for locomotive / powered mass.
    pub loco_resistance: ResistanceModel,
    /// Rolling resistance model for trailing mass.
    pub trailing_resistance: ResistanceModel,
    /// Full service braking deceleration in m/s² (> 0).
    pub service_decel_m_s2: f64,
    /// Emergency braking deceleration in m/s² (> 0).
    pub emergency_decel_m_s2: f64,
    /// Optional longitudinal jerk limit in m/s³ (e.g. 0.7 m/s³ for Vande Bharat).
    pub jerk_limit_m_s3: Option<f64>,
}

impl TrainConsist {
    #[inline]
    pub fn total_mass_t(&self) -> f64 {
        self.loco_mass_t + self.trailing_mass_t
    }

    /// Effective inertial mass in kg including rotating parts.
    #[inline]
    pub fn effective_mass_kg(&self) -> f64 {
        self.total_mass_t() * 1000.0 * self.rotational_mass_factor
    }

    /// WAP-7 locomotive + 24 LHB coaches (~596.56 m, 1,179 t).
    /// Specs from `data_source.md`:
    /// - WAP-7: 4,564 kW cont., 322.4 kN start TE, 123 t, 6 axles, 20.56 m, 140–160 km/h
    /// - LHB coach: 24.0 m, ~44 t each, disc brakes
    pub fn wap7_24_lhb() -> Self {
        let loco_mass_t = 123.0;
        let num_coaches = 24;
        let trailing_mass_t = num_coaches as f64 * 44.0;
        let length_m = 20.56 + num_coaches as f64 * 24.0; // 596.56 m

        Self {
            name: "WAP-7 + 24 LHB".to_string(),
            length_m,
            loco_mass_t,
            trailing_mass_t,
            rotational_mass_factor: 1.06,
            max_speed_m_s: 130.0 / 3.6, // 130 km/h standard LHB MPS
            traction: TractiveEffortCurve {
                max_te_n: 322_400.0,
                continuous_power_w: 4_564_000.0,
                max_accel_m_s2: None,
            },
            loco_resistance: ResistanceModel::LocoTc27 {
                axle_load_t: loco_mass_t / 6.0,
                num_axles: 6,
            },
            // Calibrated Davis curve for LHB coaches (aerodynamically cleaner than BOXN)
            trailing_resistance: ResistanceModel::Davis {
                a: 1.20,
                b: 0.0085,
                c: 0.00018,
            },
            service_decel_m_s2: 0.70,
            emergency_decel_m_s2: 1.05,
            jerk_limit_m_s3: None,
        }
    }

    /// WAG-9 locomotive + 58 loaded BOXN freight wagons (~642 m, 4,837 t).
    /// Specs from `data_source.md`:
    /// - WAG-9: 4,564 kW cont., 475 kN start TE, 123 t, 6 axles, 100 km/h
    /// - BOXN loaded: RDSO TC-27 equation
    pub fn wag9_58_boxn_loaded() -> Self {
        let loco_mass_t = 123.0;
        let num_wagons = 58;
        let trailing_mass_t = num_wagons as f64 * 81.28;
        let length_m = 20.56 + num_wagons as f64 * 10.71;

        Self {
            name: "WAG-9 + 58 BOXN (Loaded)".to_string(),
            length_m,
            loco_mass_t,
            trailing_mass_t,
            rotational_mass_factor: 1.05,
            max_speed_m_s: 100.0 / 3.6,
            traction: TractiveEffortCurve {
                max_te_n: 475_000.0,
                continuous_power_w: 4_564_000.0,
                max_accel_m_s2: None,
            },
            loco_resistance: ResistanceModel::LocoTc27 {
                axle_load_t: loco_mass_t / 6.0,
                num_axles: 6,
            },
            trailing_resistance: ResistanceModel::BoxnLoadedTc27,
            // Air-braked 58-BOXN heavy freight: ~0.30 m/s² service, ~0.50 m/s² emergency
            service_decel_m_s2: 0.30,
            emergency_decel_m_s2: 0.50,
            jerk_limit_m_s3: None,
        }
    }

    /// WAG-9H heavy-haul locomotive (510 kN start TE, 132 t) + 58 loaded BOXN freight wagons.
    /// Rated to start a ~4,846 t BOXN rake cleanly on a 1-in-150 ruling gradient under TC-27.
    pub fn wag9h_58_boxn_loaded() -> Self {
        let mut c = Self::wag9_58_boxn_loaded();
        c.name = "WAG-9H + 58 BOXN (Loaded)".to_string();
        c.loco_mass_t = 132.0;
        c.traction.max_te_n = 510_000.0;
        c.loco_resistance = ResistanceModel::LocoTc27 {
            axle_load_t: 132.0 / 6.0,
            num_axles: 6,
        };
        c
    }

    /// WAG-9H heavy-haul locomotive (510 kN start TE, 132 t) + 58 empty BOXN freight wagons (~1,435 t).
    pub fn wag9h_58_boxn_empty() -> Self {
        let mut c = Self::wag9h_58_boxn_loaded();
        c.name = "WAG-9H + 58 BOXN (Empty)".to_string();
        c.trailing_mass_t = 58.0 * 22.47; // ~1,303 t empty wagons + 132 t loco = 1,435 t
        c.trailing_resistance = ResistanceModel::BoxnEmptyTc27;
        c.service_decel_m_s2 = 0.40;
        c.emergency_decel_m_s2 = 0.65;
        c
    }

    /// Vande Bharat 16-car semi-high-speed EMU trainset.
    /// Specs from `data_source.md` & `plan.md`:
    /// - 160 km/h MPS, 800 kN max TE, 0.8 m/s² max accel
    /// - Benchmarks: 0–100 km/h in ~50 s, 0–130 km/h in ~85 s
    /// - 0.8 m/s² full service decel, 1.15 m/s² emergency decel, 0.7 m/s³ jerk limit
    pub fn vande_bharat_16_car() -> Self {
        Self {
            name: "Vande Bharat (16-car)".to_string(),
            length_m: 16.0 * 24.0, // 384.0 m
            loco_mass_t: 820.0,    // distributed traction trainset total mass
            trailing_mass_t: 0.0,
            rotational_mass_factor: 1.06,
            max_speed_m_s: 160.0 / 3.6,
            traction: TractiveEffortCurve {
                max_te_n: 800_000.0,
                continuous_power_w: 8_350_000.0,
                max_accel_m_s2: Some(0.8),
            },
            // Calibrated EMU Davis curve matching published 0-100 (~50 s) and 0-130 (~85 s)
            loco_resistance: ResistanceModel::Davis {
                a: 1.10,
                b: 0.010,
                c: 0.00022,
            },
            trailing_resistance: ResistanceModel::Davis {
                a: 0.0,
                b: 0.0,
                c: 0.0,
            },
            service_decel_m_s2: 0.80,
            emergency_decel_m_s2: 1.15,
            jerk_limit_m_s3: Some(0.70),
        }
    }

    /// 12-car AC traction Kolkata / Indian Railways Suburban EMU rake.
    /// Specs from RDSO EMU datasheet & Kolkata Suburban Rail:
    /// - 288 m length (12 x 24 m), 520 t loaded mass, 110 km/h MPS
    /// - 0.60 m/s² accel (0–40 km/h), 0.76 m/s² service decel, 1.00 m/s² emergency decel
    /// - rotational mass factor 1.06
    pub fn emu_12_car() -> Self {
        Self {
            name: "AC Traction EMU (12-car)".to_string(),
            length_m: 12.0 * 24.0, // 288.0 m
            loco_mass_t: 520.0,    // distributed traction EMU total loaded mass
            trailing_mass_t: 0.0,
            rotational_mass_factor: 1.06,
            max_speed_m_s: 110.0 / 3.6,
            traction: TractiveEffortCurve {
                max_te_n: 360_000.0,
                continuous_power_w: 3_800_000.0,
                max_accel_m_s2: Some(0.60),
            },
            loco_resistance: ResistanceModel::Davis {
                a: 1.30,
                b: 0.011,
                c: 0.00024,
            },
            trailing_resistance: ResistanceModel::Davis {
                a: 0.0,
                b: 0.0,
                c: 0.0,
            },
            service_decel_m_s2: 0.76,
            emergency_decel_m_s2: 1.00,
            jerk_limit_m_s3: Some(0.70),
        }
    }
}

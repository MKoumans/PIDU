from numpy.typing import NDArray
import torch


class OpticalParameters:
    _SYSTEM_PARAM_KEYS = (
        'th0',
        'd',
        'eps_inf',
        'drude_p',
        'drude_g',
        'w0_before',
        'wp_before',
        'g_before',
        'w0_after',
        'wp_after',
        'g_after',
    )

    def __init__(
        self,
        th0: float | torch.Tensor,
        d: float | torch.Tensor,
        eps_inf: float | torch.Tensor,
        drude_p: torch.Tensor,
        drude_g: torch.Tensor,
        w0_before: float | torch.Tensor,
        wp_before: float | torch.Tensor,
        g_before: float | torch.Tensor,
        w0_after: float | torch.Tensor,
        wp_after: float | torch.Tensor,
        g_after: float | torch.Tensor,
        opt_params: torch.Tensor | None = None,
        **kwargs,
    ) -> None:
        self.device = kwargs.get('device', 'cpu')
        self.dtype = kwargs.get('dtype', torch.float64)

        values = (
            th0, d, eps_inf, drude_p, drude_g,
            w0_before, wp_before, g_before,
            w0_after, wp_after, g_after,
        )
        for key, value in zip(self._SYSTEM_PARAM_KEYS, values):
            setattr(self, key, self._make_tensor(value, self.device, self.dtype))
        self.opt_params = self._make_tensor(opt_params, self.device, self.dtype)

        assert (
            len(th0) == len(d) == len(eps_inf) == len(drude_p) == len(drude_g) == len(opt_params)
        ), "All input parameters must have the same number of samples."
        assert (
            self.d.shape[1] == self.eps_inf.shape[1] == self.opt_params.shape[1]
        ), "All input parameters must have the same number of layers."

        self.system_params_per_layer = len(self._SYSTEM_PARAM_KEYS)
        self.key_positions = {key: idx for idx, key in enumerate(self._SYSTEM_PARAM_KEYS)}
        self.n = self.d.shape[0]
        self.n_layers = self.d.shape[1]
        self.data = self._make_dataset()
        self.data_sys = self._make_dataset_sys()
        self.ndim = self.data.ndim
        self.shape = self.data.shape
        self.input_mode = 'nxlxa'

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int | slice | torch.Tensor | None) -> torch.Tensor:
        if idx is None:
            return self.data
        if isinstance(idx, int):
            return self.data[idx][None, ...]
        return self.data[idx]

    def __repr__(self) -> str:
        return (
            f"SystemParameters(n={self.n}, n_layers={self.n_layers}, "
            f"attributes={self.data.shape[2]}, device={self.device}, dtype={self.dtype})"
        )

    @staticmethod
    def _make_tensor(item, device, dtype) -> torch.Tensor:
        if isinstance(item, torch.Tensor):
            return item.to(device=device, dtype=dtype)
        return torch.tensor(item, device=device, dtype=dtype)

    def _fill_system_params(self, data: torch.Tensor) -> None:
        if self.th0.ndim == 1:
            self.th0 = self.th0.unsqueeze(1)
        for idx, key in enumerate(self._SYSTEM_PARAM_KEYS):
            data[:, :, idx] = getattr(self, key)

    def _make_dataset(self) -> torch.Tensor:
        total_attrs = self.system_params_per_layer + self.opt_params.shape[2]
        data = torch.zeros((self.n, self.n_layers, total_attrs), device=self.device, dtype=self.dtype)
        self._fill_system_params(data)
        data[:, :, self.system_params_per_layer:] = self.opt_params
        return data

    def _make_dataset_sys(self) -> torch.Tensor:
        data = torch.zeros((self.n, self.n_layers, self.system_params_per_layer), device=self.device, dtype=self.dtype)
        self._fill_system_params(data)
        return data

    def get_np(self, idx: int | slice | torch.Tensor | None = None) -> NDArray:
        return self[idx].detach().cpu().numpy()

    def set_parameter(
        self,
        key: str,
        value: float | torch.Tensor,
        idx_sample: int | slice | torch.Tensor | None = None,
        idx_layer: int | None = None,
    ) -> None:
        if idx_sample is None:
            idx_sample = slice(None)
        if idx_layer is None:
            idx_layer = slice(None)
        if key not in self.key_positions:
            raise KeyError(f"Key '{key}' not found in system parameters.")

        pos = self.key_positions[key]
        new_value = self._make_tensor(value, self.device, self.dtype)
        self.data[idx_sample, idx_layer, pos] = new_value
        self.data_sys[idx_sample, idx_layer, pos] = new_value

    def copy(self) -> 'OpticalParameters':
        kwargs = {key: getattr(self, key).clone() for key in self._SYSTEM_PARAM_KEYS}
        return OpticalParameters(
            **kwargs,
            opt_params=self.opt_params.clone(),
            device=self.device,
            dtype=self.dtype,
        )

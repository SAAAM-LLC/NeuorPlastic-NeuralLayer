class NeuroplasticLayer(nn.Module):
    """Core neural layer that can grow and evolve with neuroplasticity in all directions"""

    def __init__(self, hidden_dim, growth_factor=1.2, dropout=0.1, layer_id=0,
                 num_heads=8, expansion_factor=4, backward_connections=None,
                 lateral_connections=None, device="cuda"):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.growth_factor = growth_factor
        self.layer_id = layer_id
        self.device = device
        self.expansion_factor = expansion_factor
        self.attention = AdaptiveAttention(hidden_dim, num_heads=num_heads, dropout=dropout)

        # Feed-forward network components
        self.gate_proj = nn.Linear(hidden_dim, expansion_factor * hidden_dim)
        self.up_proj = nn.Linear(hidden_dim, expansion_factor * hidden_dim)
        self.down_proj = nn.Linear(expansion_factor * hidden_dim, hidden_dim)

        # Normalization and regularization
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

        # Activity tracking
        self.register_buffer("neuron_importance", torch.ones(hidden_dim, device=device))
        self.register_buffer("activation_history", torch.zeros(hidden_dim, device=device))
        self.register_buffer("activation_variance", torch.zeros(hidden_dim, device=device))
        self.register_buffer("gradient_history", torch.zeros(hidden_dim, device=device))

        # Plasticity mechanisms
        self.plasticity_factor = 0.1  # Controls how much weights can change during evolution
        self.pruning_threshold = 0.05  # Threshold for pruning inactive neurons
        self.updates = 0
        self.growth_events = []

        # Backward and lateral connections (for omnidirectional growth)
        self.backward_connections = backward_connections
        self.lateral_connections = lateral_connections or {}

        # Lateral connection weights
        self.lateral_weights = nn.ParameterDict()
        for lateral_id, lateral_dim in self.lateral_connections.items():
            self.lateral_weights[str(lateral_id)] = nn.Parameter(
                torch.zeros(hidden_dim, lateral_dim, device=device)
            )
            # Initialize with small random values
            nn.init.kaiming_normal_(self.lateral_weights[str(lateral_id)], nonlinearity='relu')
            # Scale down initially to avoid disrupting trained weights
            with torch.no_grad():
                self.lateral_weights[str(lateral_id)].mul_(0.01)

        # Backward connection projection
        if self.backward_connections:
            self.backward_proj = nn.Linear(hidden_dim, self.backward_connections.hidden_dim)
            # Initialize with small random values
            nn.init.kaiming_normal_(self.backward_proj.weight, nonlinearity='relu')
            with torch.no_grad():
                self.backward_proj.weight.mul_(0.01)

        # Activation functions with learnable parameters
        self.activation_fn = ParametricActivation(hidden_dim)

        # Growth state tracking
        self.growth_state = {
            "original_dim": hidden_dim,
            "growth_events": [],
            "neuron_ages": torch.zeros(hidden_dim, device=device),
            "max_activation": torch.zeros(hidden_dim, device=device),
            "min_activation": torch.zeros(hidden_dim, device=device)
        }

    def forward(self, x, mask=None, cross_input=None, modality="text",
                lateral_inputs=None, return_activations=False):
        """
        Forward pass with tracking for neuroplasticity and multi-directional connections

        Args:
            x: Input tensor [batch_size, seq_len, hidden_dim]
            mask: Attention mask
            cross_input: Optional cross-attention input
            modality: Input modality (text, image, etc.)
            lateral_inputs: Dict of {layer_id: tensor} for lateral connections
            return_activations: Whether to return intermediate activations
        """
        if self.training:
            self.updates += 1

        batch_size, seq_len, _ = x.shape
        residual = x

        # Pre-attention normalization
        x = self.norm1(x)

        # Self/cross attention
        attn_output = self.attention(x, mask=mask, cross_input=cross_input)

        # Apply lateral connections if provided
        if lateral_inputs and self.lateral_connections:
            lateral_contributions = []
            for layer_id, lateral_input in lateral_inputs.items():
                if str(layer_id) in self.lateral_weights:
                    # Project lateral input to this layer's dimension space
                    if lateral_input.shape[-1] != self.hidden_dim:
                        # Linear projection to match dimensions
                        weight = self.lateral_weights[str(layer_id)]
                        lateral_proj = torch.einsum('blf,fe->ble', lateral_input, weight)
                    else:
                        # Direct contribution with learned weight
                        lateral_proj = lateral_input * torch.sigmoid(self.lateral_weights[str(layer_id)])

                    lateral_contributions.append(lateral_proj)

            # Add weighted lateral contributions if any
            if lateral_contributions:
                lateral_sum = sum(lateral_contributions) / len(lateral_contributions)
                attn_output = attn_output + self.dropout(lateral_sum)

        # Add residual connection
        x = residual + self.dropout(attn_output)

        # Record attention activations for neuroplasticity
        if self.training:
            with torch.no_grad():
                attn_activations = attn_output.detach().abs().mean(dim=(0, 1))
                self._update_activation_stats(attn_activations)

        # Feed-forward network with residual connection
        residual = x
        x = self.norm2(x)

        # SwiGLU-like activation
        gate_output = self.gate_proj(x)
        up_output = self.up_proj(x)
        intermediate = self.activation_fn(gate_output) * up_output

        # Track intermediate activations for neuroplasticity
        if self.training:
            with torch.no_grad():
                ffn_activations = intermediate.detach().abs().mean(dim=(0, 1))
                self._update_activation_stats(ffn_activations.mean(dim=0))

        ffn_output = self.down_proj(intermediate)
        x = residual + self.dropout(ffn_output)

        # Apply backward connections if available
        backward_signal = None
        if self.backward_connections is not None and random.random() < 0.5:  # Stochastic backward flow
            backward_signal = self.backward_proj(x.detach())

        # Return intermediate activations if requested
        if return_activations:
            return x, {
                "attn_output": attn_output,
                "ffn_output": ffn_output,
                "backward_signal": backward_signal
            }

        return x, backward_signal if self.backward_connections is not None else None

    def _update_activation_stats(self, activations):
        """Update neuron activation statistics for neuroplasticity"""
        # Exponential moving average of activations
        momentum = 0.9
        self.activation_history.mul_(momentum).add_(activations * (1 - momentum))

        # Update activation variance
        diff = activations - self.activation_history
        self.activation_variance.mul_(momentum).add_((diff * diff) * (1 - momentum))

        # Update importance based on activation and variance
        stability = torch.clamp(1.0 / (self.activation_variance + 1e-5), 0, 10)
        importance = self.activation_history * stability
        self.neuron_importance.mul_(0.95).add_(importance * 0.05)

        # Update growth state tracking
        self.growth_state["neuron_ages"] += 1
        self.growth_state["max_activation"] = torch.maximum(
            self.growth_state["max_activation"],
            activations
        )
        self.growth_state["min_activation"] = torch.minimum(
            self.growth_state["min_activation"],
            activations
        )

    def grow(self, new_dim):
        """
        Grow the layer to a new dimension size (width growth)

        Args:
            new_dim: New hidden dimension size
        """
        if new_dim <= self.hidden_dim:
            return False

        logger.info(f"Growing NeuroplasticLayer {self.layer_id} from {self.hidden_dim} to {new_dim}")

        growth_ratio = new_dim / self.hidden_dim
        growth_factor = new_dim - self.hidden_dim
        device = next(self.parameters()).device

        # Store original weights
        old_attn_weights = {
            'q_proj': self.attention.q_proj.weight.data.clone(),
            'k_proj': self.attention.k_proj.weight.data.clone(),
            'v_proj': self.attention.v_proj.weight.data.clone(),
            'o_proj': self.attention.o_proj.weight.data.clone(),
        }
        old_gate_proj = self.gate_proj.weight.data.clone()
        old_up_proj = self.up_proj.weight.data.clone()
        old_down_proj = self.down_proj.weight.data.clone()
        old_norm1_weight = self.norm1.weight.data.clone()
        old_norm1_bias = self.norm1.bias.data.clone()
        old_norm2_weight = self.norm2.weight.data.clone()
        old_norm2_bias = self.norm2.bias.data.clone()

        # Determine importance-based neuron selection for replication
        importance_scores = self.neuron_importance.clone()

        # Add noise to break ties
        importance_scores += torch.randn_like(importance_scores) * 0.01

        # Scale to [0, 1] range
        if importance_scores.max() > importance_scores.min():
            importance_scores = (importance_scores - importance_scores.min()) / (importance_scores.max() - importance_scores.min())

        # Select neurons to replicate with probability proportional to importance
        replication_probs = F.softmax(importance_scores * 2, dim=0)
        neuron_counts = torch.zeros(self.hidden_dim, dtype=torch.int)

        # Ensure each neuron is kept at least once
        neuron_counts += 1
        remaining = growth_factor - self.hidden_dim

        # Distribute remaining neurons based on importance
        if remaining > 0:
            # Multinomial sampling based on importance
            additional_counts = torch.multinomial(
                replication_probs,
                remaining,
                replacement=True
            )
            for idx in additional_counts:
                neuron_counts[idx] += 1

        # Create new modules with expanded dimensions
        self.attention = self.attention.grow(new_dim)
        expansion_hidden = new_dim * self.expansion_factor

        # Create new projections
        new_gate_proj = nn.Linear(new_dim, expansion_hidden, device=device)
        new_up_proj = nn.Linear(new_dim, expansion_hidden, device=device)
        new_down_proj = nn.Linear(expansion_hidden, new_dim, device=device)
        new_norm1 = nn.LayerNorm(new_dim, device=device)
        new_norm2 = nn.LayerNorm(new_dim, device=device)

        # Copy old weights with importance-based replication
        with torch.no_grad():
            # Helper function to copy weights with replication
            def copy_weights_with_replication(old_weights, new_weights, dim_idx=0):
                new_idx = 0
                for old_idx in range(self.hidden_dim):
                    count = neuron_counts[old_idx]
                    for _ in range(count):
                        if dim_idx == 0:  # Copy row
                            if new_idx < new_weights.size(0):
                                new_weights[new_idx] = old_weights[old_idx]
                        else:  # Copy column
                            if new_idx < new_weights.size(1):
                                new_weights[:, new_idx] = old_weights[:, old_idx]
                        new_idx += 1

                # Add noise to new connections
                if dim_idx == 0 and new_idx < new_weights.size(0):
                    fan_in = new_weights.size(1)
                    std = math.sqrt(2.0 / fan_in)
                    new_weights[new_idx:] = torch.randn_like(new_weights[new_idx:]) * std
                elif dim_idx == 1 and new_idx < new_weights.size(1):
                    fan_in = new_weights.size(0)
                    std = math.sqrt(2.0 / fan_in)
                    new_weights[:, new_idx:] = torch.randn_like(new_weights[:, new_idx:]) * std

            # Copy gate projection weights
            copy_weights_with_replication(old_gate_proj, new_gate_proj.weight.data, dim_idx=0)

            # For the output dimension
            new_idx = 0
            for old_idx in range(self.hidden_dim * self.expansion_factor):
                old_neuron = old_idx % self.hidden_dim
                old_channel = old_idx // self.hidden_dim
                count = neuron_counts[old_neuron]
                for _ in range(count):
                    new_channel = new_idx // new_dim
                    new_neuron = new_idx % new_dim
                    idx = new_channel * new_dim + new_neuron
                    if idx < expansion_hidden:
                        new_gate_proj.weight.data[idx // new_dim, idx % new_dim] = old_gate_proj[old_channel, old_neuron]
                    new_idx += 1

            # Copy up projection weights with similar approach
            copy_weights_with_replication(old_up_proj, new_up_proj.weight.data, dim_idx=0)
            new_idx = 0
            for old_idx in range(self.hidden_dim * self.expansion_factor):
                old_neuron = old_idx % self.hidden_dim
                old_channel = old_idx // self.hidden_dim
                count = neuron_counts[old_neuron]
                for _ in range(count):
                    new_channel = new_idx // new_dim
                    new_neuron = new_idx % new_dim
                    idx = new_channel * new_dim + new_neuron
                    if idx < expansion_hidden:
                        new_up_proj.weight.data[idx // new_dim, idx % new_dim] = old_up_proj[old_channel, old_neuron]
                    new_idx += 1

            # Copy down projection
            # For input dimension (columns)
            new_idx = 0
            for old_idx in range(self.hidden_dim * self.expansion_factor):
                old_neuron = old_idx % self.hidden_dim
                old_channel = old_idx // self.hidden_dim
                count = neuron_counts[old_neuron]
                for _ in range(count):
                    new_channel = new_idx // new_dim
                    new_neuron = new_idx % new_dim
                    idx = new_channel * new_dim + new_neuron
                    if idx < expansion_hidden:
                        new_down_proj.weight.data[:, idx] = old_down_proj[:, old_idx]
                    new_idx += 1

            # For output dimension (rows)
            copy_weights_with_replication(old_down_proj, new_down_proj.weight.data, dim_idx=0)

            # Copy norm weights with replication
            copy_weights_with_replication(old_norm1_weight, new_norm1.weight.data)
            copy_weights_with_replication(old_norm1_bias, new_norm1.bias.data)
            copy_weights_with_replication(old_norm2_weight, new_norm2.weight.data)
            copy_weights_with_replication(old_norm2_bias, new_norm2.bias.data)

        # Update modules
        self.gate_proj = new_gate_proj
        self.up_proj = new_up_proj
        self.down_proj = new_down_proj
        self.norm1 = new_norm1
        self.norm2 = new_norm2

        # Update lateral connections
        new_lateral_weights = nn.ParameterDict()
        for lateral_id, lateral_dim in self.lateral_connections.items():
            old_weights = self.lateral_weights[str(lateral_id)].data
            new_weights = torch.zeros(new_dim, lateral_dim, device=device)

            # Copy weights with neuron replication
            new_idx = 0
            for old_idx in range(self.hidden_dim):
                count = neuron_counts[old_idx]
                for _ in range(count):
                    if new_idx < new_dim:
                        new_weights[new_idx] = old_weights[old_idx]
                    new_idx += 1

            # Initialize new rows
            if new_idx < new_dim:
                new_weights[new_idx:] = torch.randn_like(new_weights[new_idx:]) * 0.01

            new_lateral_weights[str(lateral_id)] = nn.Parameter(new_weights)

        self.lateral_weights = new_lateral_weights

        # Update backward projection if exists
        if self.backward_connections:
            old_weights = self.backward_proj.weight.data
            new_backward_proj = nn.Linear(new_dim, self.backward_connections.hidden_dim, device=device)

            # Copy weights with neuron replication (for input dimension)
            new_idx = 0
            for old_idx in range(self.hidden_dim):
                count = neuron_counts[old_idx]
                for _ in range(count):
                    if new_idx < new_dim:
                        new_backward_proj.weight.data[:, new_idx] = old_weights[:, old_idx]
                    new_idx += 1

            # Initialize new columns
            if new_idx < new_dim:
                fan_in = new_backward_proj.weight.data.size(0)
                std = math.sqrt(2.0 / fan_in)
                new_backward_proj.weight.data[:, new_idx:] = torch.randn_like(new_backward_proj.weight.data[:, new_idx:]) * std

            # Copy bias
            new_backward_proj.bias.data = self.backward_proj.bias.data.clone()

            self.backward_proj = new_backward_proj

        # Update parametric activation
        self.activation_fn = self.activation_fn.grow(new_dim)

        # Update buffers
        old_dim = self.hidden_dim
        self.hidden_dim = new_dim

        new_importance = torch.ones(new_dim, device=device)
        new_activation_history = torch.zeros(new_dim, device=device)
        new_activation_variance = torch.zeros(new_dim, device=device)
        new_gradient_history = torch.zeros(new_dim, device=device)

        # Copy with replication
        new_idx = 0
        for old_idx in range(old_dim):
            count = neuron_counts[old_idx]
            for _ in range(count):
                if new_idx < new_dim:
                    new_importance[new_idx] = self.neuron_importance[old_idx]
                    new_activation_history[new_idx] = self.activation_history[old_idx]
                    new_activation_variance[new_idx] = self.activation_variance[old_idx]
                    new_gradient_history[new_idx] = self.gradient_history[old_idx]
                new_idx += 1

        # Register new buffers
        self.register_buffer("neuron_importance", new_importance)
        self.register_buffer("activation_history", new_activation_history)
        self.register_buffer("activation_variance", new_activation_variance)
        self.register_buffer("gradient_history", new_gradient_history)

        # Update growth state
        new_neuron_ages = torch.zeros(new_dim, device=device)
        new_max_activation = torch.zeros(new_dim, device=device)
        new_min_activation = torch.zeros(new_dim, device=device)

        # Copy with replication
        new_idx = 0
        for old_idx in range(old_dim):
            count = neuron_counts[old_idx]
            for _ in range(count):
                if new_idx < new_dim:
                    new_neuron_ages[new_idx] = self.growth_state["neuron_ages"][old_idx]
                    new_max_activation[new_idx] = self.growth_state["max_activation"][old_idx]
                    new_min_activation[new_idx] = self.growth_state["min_activation"][old_idx]
                new_idx += 1

        self.growth_state["neuron_ages"] = new_neuron_ages
        self.growth_state["max_activation"] = new_max_activation
        self.growth_state["min_activation"] = new_min_activation

        # Record growth event
        growth_event = {
            "time": time.time(),
            "old_dim": old_dim,
            "new_dim": new_dim,
            "growth_factor": growth_factor,
            "replication_map": neuron_counts.tolist(),
            "update_count": self.updates
        }

        self.growth_state["growth_events"].append(growth_event)
        self.growth_events.append(growth_event)

        return True

    def evolve(self, learning_rate=0.001, prune_neurons=True):
        """
        Evolve the layer based on activation patterns, updating weights and structure

        Args:
            learning_rate: Rate of weight adaptation during evolution
            prune_neurons: Whether to prune inactive neurons

        Returns:
            Dict containing evolution statistics and changes
        """
        if self.updates < 10:
            return {"status": "skipped", "reason": "insufficient_updates"}

        # Analyze neuron importance
        importance = self.neuron_importance.clone()
        variance = self.activation_variance.clone()

        # Normalize importance scores
        if importance.max() > importance.min():
            normalized_importance = (importance - importance.min()) / (importance.max() - importance.min())
        else:
            normalized_importance = torch.ones_like(importance)

        # Compute stability based on inverse variance
        stability = 1.0 / (variance + 1e-5)
        stability = torch.clamp(stability, 0, 10)

        # Compute adaptability score (higher for neurons that should adapt more)
        adaptability = 1.0 - torch.clamp(normalized_importance, 0, 1) * stability
        adaptability = torch.clamp(adaptability, 0.01, 1.0)

        # Apply adaptive learning rates to weights
        with torch.no_grad():
            # Adapt attention weights based on neuron importance
            attn_scale = adaptability.unsqueeze(0)
            self.attention.q_proj.weight.mul_(1.0 - learning_rate * attn_scale).add_(
                torch.randn_like(self.attention.q_proj.weight) * learning_rate * attn_scale * 0.1
            )
            self.attention.k_proj.weight.mul_(1.0 - learning_rate * attn_scale).add_(
                torch.randn_like(self.attention.k_proj.weight) * learning_rate * attn_scale * 0.1
            )
            self.attention.v_proj.weight.mul_(1.0 - learning_rate * attn_scale).add_(
                torch.randn_like(self.attention.v_proj.weight) * learning_rate * attn_scale * 0.1
            )

            # Output projection evolves based on neuron importance
            o_proj_scale = adaptability.unsqueeze(1)
            self.attention.o_proj.weight.mul_(1.0 - learning_rate * o_proj_scale).add_(
                torch.randn_like(self.attention.o_proj.weight) * learning_rate * o_proj_scale * 0.1
            )

            # FFN weight adaptation
            ffn_input_scale = adaptability.unsqueeze(0)
            self.gate_proj.weight.mul_(1.0 - learning_rate * ffn_input_scale).add_(
                torch.randn_like(self.gate_proj.weight) * learning_rate * ffn_input_scale * 0.1
            )
            self.up_proj.weight.mul_(1.0 - learning_rate * ffn_input_scale).add_(
                torch.randn_like(self.up_proj.weight) * learning_rate * ffn_input_scale * 0.1
            )

            # Down projection evolves with more care
            down_scale = adaptability.unsqueeze(1)
            self.down_proj.weight.mul_(1.0 - learning_rate * down_scale * 0.5).add_(
                torch.randn_like(self.down_proj.weight) * learning_rate * down_scale * 0.05
            )

            # Evolve lateral connections if they exist
            for lateral_id in self.lateral_weights:
                lateral_scale = adaptability.unsqueeze(1)
                self.lateral_weights[lateral_id].mul_(1.0 - learning_rate * lateral_scale).add_(
                    torch.randn_like(self.lateral_weights[lateral_id]) * learning_rate * lateral_scale * 0.1
                )

            # Evolve backward projections if they exist
            if self.backward_connections:
                back_scale = adaptability.unsqueeze(1)
                self.backward_proj.weight.mul_(1.0 - learning_rate * back_scale).add_(
                    torch.randn_like(self.backward_proj.weight) * learning_rate * back_scale * 0.1
                )

        # Pruning inactive neurons if enabled
        pruned_neurons = []
        if prune_neurons:
            inactive_threshold = self.pruning_threshold
            inactive_mask = normalized_importance < inactive_threshold

            # Don't prune too many neurons at once (max 10%)
            max_to_prune = max(1, int(0.1 * self.hidden_dim))

            if inactive_mask.sum() > 0:
                inactive_indices = torch.where(inactive_mask)[0]

                # Limit number of neurons to prune
                prune_count = min(len(inactive_indices), max_to_prune)
                to_prune = inactive_indices[:prune_count]

                for idx in to_prune:
                    idx_item = idx.item()

                    # Record pruned neuron
                    pruned_neurons.append({
                        "index": idx_item,
                        "importance": normalized_importance[idx_item].item(),
                        "age": self.growth_state["neuron_ages"][idx_item].item()
                    })

                    # Reset the neuron (reinitialize weights)
                    with torch.no_grad():
                        # Generate new random weights for attention
                        self.attention.q_proj.weight[:, idx_item] = torch.randn_like(self.attention.q_proj.weight[:, idx_item]) * 0.02
                        self.attention.k_proj.weight[:, idx_item] = torch.randn_like(self.attention.k_proj.weight[:, idx_item]) * 0.02
                        self.attention.v_proj.weight[:, idx_item] = torch.randn_like(self.attention.v_proj.weight[:, idx_item]) * 0.02
                        self.attention.o_proj.weight[idx_item, :] = torch.randn_like(self.attention.o_proj.weight[idx_item, :]) * 0.02

                        # Reset FFN weights
                        self.gate_proj.weight[idx_item, :] = torch.randn_like(self.gate_proj.weight[idx_item, :]) * 0.02
                        self.up_proj.weight[idx_item, :] = torch.randn_like(self.up_proj.weight[idx_item, :]) * 0.02
                        self.down_proj.weight[:, idx_item] = torch.randn_like(self.down_proj.weight[:, idx_item]) * 0.02

                        # Reset lateral weights
                        for lateral_id in self.lateral_weights:
                            self.lateral_weights[lateral_id][idx_item, :] = torch.randn_like(self.lateral_weights[lateral_id][idx_item, :]) * 0.02

                        # Reset backward weights
                        if self.backward_connections:
                            self.backward_proj.weight[:, idx_item] = torch.randn_like(self.backward_proj.weight[:, idx_item]) * 0.02

                        # Reset activation tracking
                        self.neuron_importance[idx_item] = 1.0
                        self.activation_history[idx_item] = 0.0
                        self.activation_variance[idx_item] = 1.0
                        self.gradient_history[idx_item] = 0.0

                        # Reset growth state
                        self.growth_state["neuron_ages"][idx_item] = 0
                        self.growth_state["max_activation"][idx_item] = 0
                        self.growth_state["min_activation"][idx_item] = 0

        # Evolve the parametric activation function
        self.activation_fn.evolve(learning_rate)

        # Evolution statistics
        evolution_stats = {
            "status": "completed",
            "layer_id": self.layer_id,
            "updates": self.updates,
            "hidden_dim": self.hidden_dim,
            "mean_importance": normalized_importance.mean().item(),
            "max_importance": normalized_importance.max().item(),
            "min_importance": normalized_importance.min().item(),
            "pruned_neurons": pruned_neurons,
            "pruned_count": len(pruned_neurons),
            "timestamp": time.time()
        }

        return evolution_stats

    def add_lateral_connection(self, layer_id, hidden_dim):
        """
        Add a lateral connection to another layer

        Args:
            layer_id: ID of the layer to connect to
            hidden_dim: Hidden dimension of the target layer
        """
        if str(layer_id) in self.lateral_connections:
            # Update existing connection dimension
            old_dim = self.lateral_connections[str(layer_id)]
            if old_dim == hidden_dim:
                return False

            # Resize the weight matrix
            old_weights = self.lateral_weights[str(layer_id)].data
            new_weights = torch.zeros(self.hidden_dim, hidden_dim, device=old_weights.device)

            # Copy existing weights where dimensions match
            min_rows = min(old_weights.size(0), new_weights.size(0))
            min_cols = min(old_weights.size(1), new_weights.size(1))
            new_weights[:min_rows, :min_cols] = old_weights[:min_rows, :min_cols]

            # Initialize new weights
            if hidden_dim > old_dim:
                # Initialize new columns
                new_weights[:, old_dim:] = torch.randn_like(new_weights[:, old_dim:]) * 0.01

            # Update connection
            self.lateral_connections[str(layer_id)] = hidden_dim
            self.lateral_weights[str(layer_id)] = nn.Parameter(new_weights)
        else:
            # Create new connection
            device = next(self.parameters()).device
            weights = torch.zeros(self.hidden_dim, hidden_dim, device=device)
            # Initialize with small random values
            nn.init.kaiming_normal_(weights, nonlinearity='relu')
            weights.mul_(0.01)  # Start with small values

            # Add connection
            self.lateral_connections[str(layer_id)] = hidden_dim
            self.lateral_weights[str(layer_id)] = nn.Parameter(weights)

        return True

    def set_backward_connection(self, backward_layer):
        """
        Set or update backward connection

        Args:
            backward_layer: Layer to connect backwards to
        """
        device = next(self.parameters()).device

        if self.backward_connections:
            old_dim = self.backward_connections.hidden_dim
            if old_dim == backward_layer.hidden_dim and self.backward_connections == backward_layer:
                return False

        self.backward_connections = backward_layer
        self.backward_proj = nn.Linear(self.hidden_dim, backward_layer.hidden_dim, device=device)

        # Initialize with small random values
        nn.init.kaiming_normal_(self.backward_proj.weight, nonlinearity='relu')
        self.backward_proj.weight.data.mul_(0.01)  # Start with small values

        return True

    def get_neuron_stats(self):
        """Get detailed statistics about neuron activity and importance"""
        with torch.no_grad():
            stats = {
                "importance": self.neuron_importance.cpu().numpy().tolist(),
                "activation": self.activation_history.cpu().numpy().tolist(),
                "variance": self.activation_variance.cpu().numpy().tolist(),
                "ages": self.growth_state["neuron_ages"].cpu().numpy().tolist(),
                "growth_events": self.growth_events,
                "lateral_connections": list(self.lateral_connections.keys()),
                "has_backward": self.backward_connections is not None
            }
        return stats

                        # Reset backward weights
                        if self.backward_connections:
                            self.backward_proj.weight[:, idx_item] = torch.randn_like(self.backward_proj.weight[:, idx_item]) * 0.02

                        # Reset activation tracking
                        self.neuron_importance[idx_item] = 1.0
                        self.activation_history[idx_item] = 0.0
                        self.activation_variance[idx_item] = 1.0
                        self.gradient_history[idx_item] = 0.0

                        # Reset growth state
                        self.growth_state["neuron_ages"][idx_item] = 0
                        self.growth_state["max_activation"][idx_item] = 0
                        self.growth_state["min_activation"][idx_item] = 0

        # Evolve the parametric activation function
        self.activation_fn.evolve(learning_rate)

        # Evolution statistics
        evolution_stats = {
            "status": "completed",
            "layer_id": self.layer_id,
            "updates": self.updates,
            "hidden_dim": self.hidden_dim,
            "mean_importance": normalized_importance.mean().item(),
            "max_importance": normalized_importance.max().item(),
            "min_importance": normalized_importance.min().item(),
            "pruned_neurons": pruned_neurons,
            "pruned_count": len(pruned_neurons),
            "timestamp": time.time()
        }

        return evolution_stats

    def add_lateral_connection(self, layer_id, hidden_dim):
        """
        Add a lateral connection to another layer

        Args:
            layer_id: ID of the layer to connect to
            hidden_dim: Hidden dimension of the target layer
        """
        if str(layer_id) in self.lateral_connections:
            # Update existing connection dimension
            old_dim = self.lateral_connections[str(layer_id)]
            if old_dim == hidden_dim:
                return False

            # Resize the weight matrix
            old_weights = self.lateral_weights[str(layer_id)].data
            new_weights = torch.zeros(self.hidden_dim, hidden_dim, device=old_weights.device)

            # Copy existing weights where dimensions match
            min_rows = min(old_weights.size(0), new_weights.size(0))
            min_cols = min(old_weights.size(1), new_weights.size(1))
            new_weights[:min_rows, :min_cols] = old_weights[:min_rows, :min_cols]

            # Initialize new weights
            if hidden_dim > old_dim:
                # Initialize new columns
                new_weights[:, old_dim:] = torch.randn_like(new_weights[:, old_dim:]) * 0.01

            # Update connection
            self.lateral_connections[str(layer_id)] = hidden_dim
            self.lateral_weights[str(layer_id)] = nn.Parameter(new_weights)
        else:
            # Create new connection
            device = next(self.parameters()).device
            weights = torch.zeros(self.hidden_dim, hidden_dim, device=device)
            # Initialize with small random values
            nn.init.kaiming_normal_(weights, nonlinearity='relu')
            weights.mul_(0.01)  # Start with small values

            # Add connection
            self.lateral_connections[str(layer_id)] = hidden_dim
            self.lateral_weights[str(layer_id)] = nn.Parameter(weights)

        return True

    def set_backward_connection(self, backward_layer):
        """
        Set or update backward connection

        Args:
            backward_layer: Layer to connect backwards to
        """
        device = next(self.parameters()).device

        if self.backward_connections:
            old_dim = self.backward_connections.hidden_dim
            if old_dim == backward_layer.hidden_dim and self.backward_connections == backward_layer:
                return False

        self.backward_connections = backward_layer
        self.backward_proj = nn.Linear(self.hidden_dim, backward_layer.hidden_dim, device=device)

        # Initialize with small random values
        nn.init.kaiming_normal_(self.backward_proj.weight, nonlinearity='relu')
        self.backward_proj.weight.data.mul_(0.01)  # Start with small values

        return True

    def get_neuron_stats(self):
        """Get detailed statistics about neuron activity and importance"""
        with torch.no_grad():
            stats = {
                "importance": self.neuron_importance.cpu().numpy().tolist(),
                "activation": self.activation_history.cpu().numpy().tolist(),
                "variance": self.activation_variance.cpu().numpy().tolist(),
                "ages": self.growth_state["neuron_ages"].cpu().numpy().tolist(),
                "growth_events": self.growth_events,
                "lateral_connections": list(self.lateral_connections.keys()),
                "has_backward": self.backward_connections is not None
            }
        return stats


class ParametricActivation(nn.Module):
    """Learnable activation function with adaptive parameters"""

    def __init__(self, hidden_dim, init_fn='silu'):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.init_fn = init_fn

        # Parametric coefficients per neuron
        self.register_parameter("alpha", nn.Parameter(torch.ones(hidden_dim)))
        self.register_parameter("beta", nn.Parameter(torch.zeros(hidden_dim)))
        self.register_parameter("gamma", nn.Parameter(torch.ones(hidden_dim)))

        # Initialize parameters based on activation function
        self._initialize_parameters()

        # Activation usage tracking
        self.register_buffer("usage_counts", torch.zeros(hidden_dim))
        self.register_buffer("activation_means", torch.zeros(hidden_dim))
        self.register_buffer("activation_vars", torch.ones(hidden_dim))

    def _initialize_parameters(self):
        """Initialize parameters based on the selected activation function"""
        if self.init_fn == 'silu':
            # SiLU/Swish initialization
            with torch.no_grad():
                self.alpha.fill_(1.0)
                self.beta.fill_(0.0)
                self.gamma.fill_(1.0)
        elif self.init_fn == 'gelu':
            # GELU-like initialization
            with torch.no_grad():
                self.alpha.fill_(1.0)
                self.beta.fill_(0.0)
                self.gamma.fill_(1.702)  # Approximate GELU with this gamma value
        elif self.init_fn == 'relu':
            # ReLU-like initialization
            with torch.no_grad():
                self.alpha.fill_(1.0)
                self.beta.fill_(0.0)
                self.gamma.fill_(10.0)  # High gamma approximates ReLU
        else:
            # Default to SiLU/Swish
            with torch.no_grad():
                self.alpha.fill_(1.0)
                self.beta.fill_(0.0)
                self.gamma.fill_(1.0)

    def forward(self, x):
        """Apply parametric activation function"""
        # Extract last dimension for per-neuron parameters
        if x.dim() > 1 and x.size(-1) == self.hidden_dim:
            # Apply the parametric activation (generalized Swish/SiLU)
            return self.alpha * x * torch.sigmoid(self.gamma * x + self.beta)
        else:
            # Fallback for dimension mismatch - use standard SiLU
            return F.silu(x)

    def grow(self, new_dim):
        """Grow activation function to a new dimension"""
        if new_dim <= self.hidden_dim:
            return self

        device = self.alpha.device
        new_activation = ParametricActivation(new_dim, self.init_fn)
        new_activation.to(device)

        # Copy existing parameters
        with torch.no_grad():
            new_activation.alpha.data[:self.hidden_dim] = self.alpha.data
            new_activation.beta.data[:self.hidden_dim] = self.beta.data
            new_activation.gamma.data[:self.hidden_dim] = self.gamma.data

            # Initialize new parameters based on the mean of existing ones
            alpha_mean = self.alpha.data.mean().item()
            beta_mean = self.beta.data.mean().item()
            gamma_mean = self.gamma.data.mean().item()

            new_activation.alpha.data[self.hidden_dim:] = alpha_mean + torch.randn(new_dim - self.hidden_dim, device=device) * 0.01
            new_activation.beta.data[self.hidden_dim:] = beta_mean + torch.randn(new_dim - self.hidden_dim, device=device) * 0.01
            new_activation.gamma.data[self.hidden_dim:] = gamma_mean + torch.randn(new_dim - self.hidden_dim, device=device) * 0.01

            # Copy usage statistics
            new_activation.usage_counts.data[:self.hidden_dim] = self.usage_counts.data
            new_activation.activation_means.data[:self.hidden_dim] = self.activation_means.data
            new_activation.activation_vars.data[:self.hidden_dim] = self.activation_vars.data

        return new_activation

    def evolve(self, learning_rate=0.001):
        """Evolve activation parameters based on usage and activation statistics"""
        with torch.no_grad():
            # Only evolve parameters that have been used
            usage_mask = (self.usage_counts > 0).float()

            # Calculate adaptability for each parameter
            adaptability = 1.0 / (self.usage_counts + 1.0)
            adaptability = adaptability * usage_mask

            # Add small random adjustments proportional to adaptability
            self.alpha.data += torch.randn_like(self.alpha) * learning_rate * adaptability
            self.beta.data += torch.randn_like(self.beta) * learning_rate * adaptability
            self.gamma.data += torch.randn_like(self.gamma) * learning_rate * adaptability

            # Ensure parameters stay within reasonable bounds
            self.alpha.data.clamp_(0.5, 2.0)
            self.beta.data.clamp_(-2.0, 2.0)
            self.gamma.data.clamp_(0.5, 10.0)

        return {"evolved": True, "param_count": self.hidden_dim}

import java.util.Arrays;

/**
 * Implementation of an N-dimensional array backed by a flat linear memory layout
 * (Row-Major Order) with assign and read access operations.
 */
public class NDArray {

    // One-dimensional array used solely to store the N-dimensional array elements
    private final int[] data;

    // Length of each dimension in the N-dimensional array
    private final int[] shape;

    // Stride (step size) for each dimension used to compute the linear offset in data
    private final int[] strides;

    // Number of dimensions (N)
    private final int dimensionCount;

    /**
     * Constructs an N-dimensional array with the specified dimension sizes.
     *
     * @param shape size of each dimension (every dimension must be greater than 0)
     * @throws IllegalArgumentException if shape is null, empty, or contains a non-positive dimension size
     * @throws ArithmeticException      if the total element count exceeds Integer.MAX_VALUE
     */
    public NDArray(int... shape) {
        if (shape == null) {
            throw new IllegalArgumentException("Shape array cannot be null.");
        }
        if (shape.length == 0) {
            throw new IllegalArgumentException("Array must have at least one dimension.");
        }

        this.dimensionCount = shape.length;
        this.shape = new int[this.dimensionCount];
        this.strides = new int[this.dimensionCount];

        // Compute total capacity and validate each dimension size
        long totalElements = 1L;
        for (int dim = 0; dim < this.dimensionCount; dim++) {
            int dimLength = shape[dim];
            if (dimLength <= 0) {
                throw new IllegalArgumentException(
                        "Invalid length for dimension " + dim + ": " + dimLength + ". Dimension size must be greater than 0."
                );
            }
            this.shape[dim] = dimLength;

            totalElements *= dimLength;
            if (totalElements > Integer.MAX_VALUE) {
                throw new ArithmeticException(
                        "Total array capacity exceeds Integer.MAX_VALUE."
                );
            }
        }

        // Allocate the one-dimensional array solely for storing data
        this.data = new int[(int) totalElements];

        // Compute strides for mapping N-dimensional indices to linear memory offsets
        calculateStrides();
    }

    /**
     * Computes row-major strides for each dimension:
     * - The stride of the last dimension is always 1.
     * - For earlier dimensions (from right to left): strides[dim] = strides[dim + 1] * shape[dim + 1].
     */
    private void calculateStrides() {
        this.strides[this.dimensionCount - 1] = 1;
        for (int dim = this.dimensionCount - 2; dim >= 0; dim--) {
            this.strides[dim] = this.strides[dim + 1] * this.shape[dim + 1];
        }
    }

    /**
     * Validates the given N-dimensional indices and computes the corresponding
     * linear offset inside the one-dimensional data array.
     * Formula: offset = sum(indices[dim] * strides[dim])
     *
     * @param indices coordinates across all dimensions
     * @return linear offset in the data array
     * @throws IllegalArgumentException  if indices is null or its length does not match dimensionCount
     * @throws IndexOutOfBoundsException if any index is outside [0, shape[dim] - 1]
     */
    public int calculateOffset(int... indices) {
        if (indices == null) {
            throw new IllegalArgumentException("Indices array cannot be null.");
        }

        if (indices.length != this.dimensionCount) {
            throw new IllegalArgumentException(
                    "Expected " + this.dimensionCount +
                    " indices, but received " + indices.length + "."
            );
        }

        long offset = 0L;

        for (int dim = 0; dim < this.dimensionCount; dim++) {
            int idx = indices[dim];
            int dimSize = this.shape[dim];
            if (idx < 0 || idx >= dimSize) {
                throw new IndexOutOfBoundsException(
                        "Index " + idx + " is out of bounds for dimension " + dim +
                        " with valid range [0, " + (dimSize - 1) + "]."
                );
            }

            offset += (long) idx * this.strides[dim];
        }

        return Math.toIntExact(offset);
    }

    /**
     * Assigns a value to the element at the specified N-dimensional coordinates.
     *
     * @param value   value to store
     * @param indices target coordinates across all dimensions
     */
    public void assign(int value, int... indices) {
        int offset = calculateOffset(indices);
        this.data[offset] = value;
    }

    /**
     * Reads the value stored at the specified N-dimensional coordinates.
     *
     * @param indices target coordinates across all dimensions
     * @return stored value at the given coordinates
     */
    public int read(int... indices) {
        int offset = calculateOffset(indices);
        return this.data[offset];
    }

    /**
     * Returns a defensive copy of the array shape.
     */
    public int[] getShape() {
        return Arrays.copyOf(this.shape, this.dimensionCount);
    }

    /**
     * Returns a defensive copy of the computed dimension strides.
     */
    public int[] getStrides() {
        return Arrays.copyOf(this.strides, this.dimensionCount);
    }

    /**
     * Returns the number of dimensions (N).
     */
    public int getDimensionCount() {
        return this.dimensionCount;
    }

    /**
     * Returns the total capacity of the underlying one-dimensional data array.
     */
    public int getTotalSize() {
        return this.data.length;
    }
}
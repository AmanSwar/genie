

#define typing

Int = int | None

# generic functions
def default(value, default_value):
      return value if value is not None else default_value


def exists(value):
  return value if value != None else None